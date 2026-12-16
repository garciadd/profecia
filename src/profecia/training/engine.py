"""Incremental fitting, post-epoch metrics and per-job checkpoints."""
from pathlib import Path
import copy
import time
import os
import hashlib
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, RobustScaler

from profecia.data.master import write_json
from profecia.models.registry import build, options
from .config import NEURAL, digest
from .scheduling import scheduler_options, make_scheduler
from .inputs import ArrayContext, Samples, Fitted


def metrics(y, prediction):
    y = np.asarray(y, float)
    p = np.asarray(prediction, float)
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Metrics contain nonfinite values or no observations")
    r = p - y
    den = np.sum((y - y.mean()) ** 2)
    return dict(n=len(y), mse=float(np.mean(r * r)), rmse=float(np.sqrt(np.mean(r * r))),
                mae=float(np.mean(abs(r))), bias=float(r.mean()), r2=float(1 - np.sum(r * r) / den) if den > 1e-12 else None)


def fit(model, params, scaler, seed, features, target, train, frame, validation=None, work=None, identity=None):
    p = options(model, params)
    neural = model in NEURAL
    monitor_metric = p.get("monitor", "mse")
    policy = scheduler_options(p.get("scheduler")) if neural else {"name": "none"}
    replay = p.get("lr_schedule") if neural else None
    if neural and policy["name"] == "plateau" and validation is None and replay is None:
        raise ValueError("Plateau scheduling needs validation or a saved lr_schedule; use train_final to replay a selected schedule")
    scheduler = None
    if len(train) < 2:
        raise ValueError("Menos de dos observaciones TRAIN")
    if validation is not None and np.intersect1d(train.sample_id, validation.sample_id).size:
        raise ValueError("TRAIN y VALIDATION se solapan")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    ids_hash = lambda rows: hashlib.sha256(np.sort(rows.sample_id.to_numpy(dtype="int64")).tobytes()).hexdigest()
    identity = digest(dict(source=identity, model=model, params=p, scaler=scaler, seed=seed,
                           features=features, target=target, train=ids_hash(train),
                           validation=ids_hash(validation) if validation is not None else None))
    checkpoint = work / ("last.pt" if neural else "last.joblib")
    x = train[features].to_numpy(dtype="float32")
    y = train[target].to_numpy(dtype="float32")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("El TRAIN contiene valores ausentes")
    r = Fitted()
    r.name, r.params, r.features, r.target, r.seed = model, p, features, target, seed
    use_scaler = "standard" if scaler == "auto" and neural else "none" if scaler == "auto" else scaler
    r.scaler = (StandardScaler() if use_scaler == "standard" else RobustScaler() if use_scaler == "robust" else None)
    if r.scaler is not None:
        r.scaler.fit(x)
    r.mean, r.scale = float(y.mean()), max(float(y.std()), .001)
    history, best, best_value, best_step, start = [], None, float("inf"), 0, 0
    if neural:
        import torch
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_num_threads(p["threads"])
        r.device = ("cuda" if torch.cuda.is_available() else "cpu") if p["device"] == "auto" else p["device"]
        if r.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA solicitada pero no disponible")
        r.model = build(model, len(features) + (model != "MLP"), p, seed).to(r.device)
        optimizer = torch.optim.Adam(r.model.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"])
        scheduler = make_scheduler(optimizer, policy) if replay is None else None
        generator = torch.Generator().manual_seed(seed)
    else:
        r.model = build(model, p.get("n_features", len(features)), {**p, "warm_start": True}, seed)
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False) if neural else joblib.load(checkpoint)
        if state["identity"] != identity:
            raise ValueError("Checkpoint incompatible dentro del mismo ajuste; conserva la carpeta y revisa su identidad")
        history, best, best_value, best_step, start = (state[k] for k in ["history", "best", "best_value", "best_step", "step"])
        r.scaler = state["scaler"]
        if neural:
            r.model.load_state_dict(state["weights"])
            optimizer.load_state_dict(state["optimizer"])
            if scheduler is not None:
                if state.get("scheduler") is None:
                    raise ValueError("Checkpoint is missing scheduler state; retain it and inspect the configuration")
                scheduler.load_state_dict(state["scheduler"])
            if state.get("monitor_metric", "mse") != monitor_metric:
                raise ValueError("Checkpoint monitor metric differs from this fit")
            # Old checkpoints used a constant base rate and did not store LR columns.
            for row in history:
                row.setdefault("learning_rate", p["learning_rate"])
                row.setdefault("next_learning_rate", p["learning_rate"])
            for v in optimizer.state.values():
                for key, value in v.items():
                    if torch.is_tensor(value):
                        v[key] = value.to(r.device)
            generator.set_state(state["generator"])
            torch.set_rng_state(state["rng"])
            if r.device == "cuda" and state.get("cuda_rng"):
                torch.cuda.set_rng_state_all(state["cuda_rng"])
        else:
            r.model = state["model"]
        print(f"Resuming {model} from step {start}", flush=True)
    if neural:
        del x  # Scaler is fitted; do not retain another full TRAIN feature matrix.
    ctx = ArrayContext(frame, features, r.scaler) if neural and model != "MLP" else None
    if neural:
        from torch.utils.data import DataLoader
        ds = Samples(train, ctx, model, p, features, r.scaler, target, r.mean, r.scale)
        from .batches import prepare, passthrough
        batch_mode = prepare(ds, r.device)
        write_json(work / "execution.json", dict(device=str(next(r.model.parameters()).device),
                   batch_mode=batch_mode, gpu=torch.cuda.get_device_name() if r.device == 'cuda' else None))
        loader = DataLoader(ds, batch_size=p["batch_size"], shuffle=True, generator=generator,
                            num_workers=0, collate_fn=passthrough)
        limit = p["epochs"]
        steps = list(range(start + 1, limit + 1))
    else:
        x = r.scaler.transform(x) if r.scaler is not None else x
        limit = p.get("n_estimators", 200) if model == "RF" else p.get("max_iter", 200)
        increment = 50 if model == "RF" else 1
        steps = list(range(start + increment, limit + 1, increment))
        if start < limit and (not steps or steps[-1] != limit):
            steps.append(limit)
    patience = p.get("patience", 12)
    if validation is not None and model != "RF" and start and start - best_step >= patience:
        steps = []
    monitor = np.random.default_rng(seed).choice(len(train), min(len(train), p.get("monitor_rows", 2048)), replace=False)
    performance_file = work / "performance.csv"
    performance = pd.read_csv(performance_file).to_dict('records') if performance_file.exists() else []
    reported_batch = False
    for step in steps:
        epoch_start = time.perf_counter()
        supply_seconds = 0.
        epoch_lr = None
        if neural:
            if replay is not None:
                for group in optimizer.param_groups:
                    group["lr"] = float(replay[step - 1])
            epoch_lr = float(optimizer.param_groups[0]["lr"])
        # One on-device finite flag avoids a CPU synchronization for every batch.
        finite_epoch = torch.ones((), dtype=torch.bool, device=r.device) if neural and r.device == "cuda" else None
        if neural:
            r.model.train()
            iterator = iter(loader)
            while True:
                before_batch = time.perf_counter()
                try:
                    bx, by = next(iterator)
                except StopIteration:
                    break
                supply_seconds += time.perf_counter() - before_batch
                bx, by = bx.to(r.device), by.to(r.device)
                if not reported_batch:
                    model_device = next(r.model.parameters()).device
                    if bx.device != model_device or by.device != model_device:
                        raise RuntimeError('Model, predictors and labels are on different devices')
                    write_json(work / "execution.json", dict(device=str(model_device),
                        input_device=str(bx.device), target_device=str(by.device), input_shape=list(bx.shape),
                        batch_mode=batch_mode, gpu=torch.cuda.get_device_name() if r.device == 'cuda' else None))
                    reported_batch = True
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(r.model(bx), by)
                if finite_epoch is not None:
                    finite_epoch.logical_and_(torch.isfinite(loss.detach()))
                elif not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(r.model.parameters(), 1.)
                optimizer.step()
            if r.device == 'cuda':
                torch.cuda.synchronize()
                if not finite_epoch.item():
                    # No invalid epoch is evaluated, selected or checkpointed.
                    raise FloatingPointError("Non-finite CUDA loss; last completed checkpoint retained")
        else:
            r.model.set_params(**{"n_estimators" if model == "RF" else "max_iter": step})
            r.model.fit(x, y)
        training_seconds = time.perf_counter() - epoch_start
        metrics_start = time.perf_counter()
        evaluate = model != "RF" or step == limit
        if evaluate:
            tm = metrics(y[monitor], r.predict(train.iloc[monitor], ctx))
            vm = metrics(validation[target], r.predict(validation, ctx)) if validation is not None else None
            history.append(dict(step=step, train_mse=tm["mse"], train_mae=tm["mae"],
                                val_mse=vm["mse"] if vm else np.nan, val_mae=vm["mae"] if vm else np.nan))
            if vm is not None and vm[monitor_metric] < best_value:
                best_value, best_step = vm[monitor_metric], step
                best = {k: v.detach().cpu().clone() for k, v in r.model.state_dict().items()} if neural else copy.deepcopy(r.model) if model != "RF" else None
            if scheduler is not None:
                scheduler.step(vm[monitor_metric])
            if neural:
                history[-1].update(learning_rate=epoch_lr,
                    next_learning_rate=float(replay[step]) if replay is not None and step < limit
                    else float(optimizer.param_groups[0]["lr"]))
            unit = "epoch" if neural else "trees" if model == "RF" else "iteration"
            print(f"{model} · {unit} {step}/{limit} · TRAIN MSE={tm['mse']:.6f} MAE={tm['mae']:.6f}" + (f" | VALIDATION MSE={vm['mse']:.6f} MAE={vm['mae']:.6f}" if vm else "") + (f" | LR={epoch_lr:.3g}" if neural and (scheduler is not None or replay is not None) else ""), flush=True)
        else:
            print(f"RF · trees {step}/{limit} · checkpoint guardado", flush=True)
        metrics_seconds = time.perf_counter() - metrics_start
        compute_seconds = None  # Retained CSV column; per-batch timing events disabled.
        checkpoint_start = time.perf_counter()
        state = dict(identity=identity, step=step, history=history, scaler=r.scaler, best=best,
                     best_value=best_value, best_step=best_step, monitor_metric=monitor_metric)
        if neural:
            state.update(weights={k: v.detach().cpu() for k, v in r.model.state_dict().items()},
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict() if scheduler is not None else None, generator=generator.get_state(), rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if r.device == "cuda" else None)
        else:
            state["model"] = r.model
        temporary = checkpoint.with_suffix(".tmp")
        if neural:
            torch.save(state, temporary)
        else:
            joblib.dump(state, temporary)
        os.replace(temporary, checkpoint)
        history_temp = work / ".history.tmp.csv"
        pd.DataFrame(history).to_csv(history_temp, index=False)
        os.replace(history_temp, work / "history.csv")
        checkpoint_seconds = time.perf_counter() - checkpoint_start
        performance.append(dict(step=step, train_wall_seconds=training_seconds,
            batch_supply_host_seconds=supply_seconds, metrics_wall_seconds=metrics_seconds,
            checkpoint_wall_seconds=checkpoint_seconds, cuda_train_event_seconds=compute_seconds,
            epoch_wall_seconds=time.perf_counter()-epoch_start))
        performance_temp = work / ".performance.tmp.csv"
        pd.DataFrame(performance).to_csv(performance_temp, index=False)
        os.replace(performance_temp, performance_file)
        if validation is not None and model != "RF" and step - best_step >= patience:
            break
    if best is not None and validation is not None:
        r.model.load_state_dict(best) if neural else setattr(r, "model", best)
    summary = dict(best_step=best_step if validation is not None else limit,
                   last_step=history[-1]["step"] if history else start,
                   best_at_limit=best_step == limit if validation is not None else None,
                   validation=metrics(validation[target], r.predict(validation, ctx)) if validation is not None else None,
                   train_rows=len(train), validation_rows=len(validation) if validation is not None else 0,
                   device=getattr(r, "device", "cpu"), identity=identity,
                   monitor_metric=monitor_metric,
                   learning_rate_policy="replay" if replay is not None else policy["name"] if scheduler is not None else "constant")
    write_json(work / "fit_summary.json", summary)
    return r, pd.DataFrame(history), summary
