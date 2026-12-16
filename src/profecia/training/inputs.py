"""Ventanas lazy adaptadas de CLIMATRA: solo X conocidos, contexto causal y presencia."""
import numpy as np
from profecia.training.config import NEURAL


class ArrayContext:
    def __init__(self, frame, features, scaler):
        x = frame[features].to_numpy(dtype="float32")
        valid = np.isfinite(x).all(axis=1)
        if scaler is not None:
            x = scaler.transform(x).astype("float32")
        self.x = np.where(valid[:, None], x, 0.)
        self.present = valid
        self.pixels = np.sort(frame.pixel_id.unique())
        self.pixel_index = np.full(259200, -1, np.int32)
        self.pixel_index[self.pixels] = np.arange(len(self.pixels))
        self.nt = int(frame.time_index.max()) + 1
        self.lookup = np.full((len(self.pixels), self.nt), -1, np.int32)
        self.lookup[self.pixel_index[frame.pixel_id.to_numpy(int)], frame.time_index.to_numpy(int)] = np.arange(len(frame))


class Samples:
    def __init__(self, rows, context, model, params, features, scaler, target, mean, scale):
        self.p = rows.pixel_id.to_numpy(int)
        self.t = rows.time_index.to_numpy(int)
        self.y = ((rows[target].to_numpy(dtype="float32") - mean) / scale).astype("float32")
        self.context, self.model, self.params = context, model, params
        if model == "MLP":
            x = rows[features].to_numpy(dtype="float32")
            self.x = scaler.transform(x).astype("float32") if scaler is not None else x
        self.patch = params.get("patch_size", 1)
        self.sequence = params.get("sequence_length", 1)
        self.dr, self.dc = np.meshgrid(np.arange(self.patch) - self.patch // 2, np.arange(self.patch) - self.patch // 2, indexing="ij")

    def __len__(self):
        return len(self.y)

    def __getitems__(self, indices):
        from .batches import gather
        return gather(self, indices)

    def __getitem__(self, i):
        import torch
        if self.model == "MLP":
            return torch.from_numpy(self.x[i]), torch.tensor(self.y[i])
        ctx = self.context
        r, col = divmod(int(self.p[i]), 720)
        rr, cc = r + self.dr, (col + self.dc) % 720
        p = rr * 720 + cc
        ts = np.arange(self.t[i] - self.sequence + 1, self.t[i] + 1)
        pi = ctx.pixel_index[np.clip(p, 0, 259199)]
        ok = (rr[None] >= 0) & (rr[None] < 360) & (pi[None] >= 0) & (ts[:, None, None] >= 0) & (ts[:, None, None] < ctx.nt)
        idx = ctx.lookup[np.maximum(pi[None], 0), np.clip(ts[:, None, None], 0, ctx.nt - 1)]
        ok &= (idx >= 0) & ctx.present[np.maximum(idx, 0)]
        values = np.where(ok[..., None], ctx.x[np.maximum(idx, 0)], 0.)
        values = np.concatenate([values, ok[..., None].astype("float32")], axis=-1)
        if self.model in ["CNN1D", "LSTM"]:
            values = values[:, 0, 0, :]
        else:
            values = values.transpose(0, 3, 1, 2)
            if self.model == "CNN2D":
                values = values[0]
        return torch.from_numpy(np.ascontiguousarray(values, dtype="float32")), torch.tensor(self.y[i])


class Fitted:
    def predict(self, rows, context=None, batch_size=None):
        if self.name not in NEURAL:
            x = rows[self.features].to_numpy(dtype="float32")
            return self.model.predict(self.scaler.transform(x) if self.scaler is not None else x)
        import torch
        from torch.utils.data import DataLoader
        params = self.params
        ctx = context if isinstance(context, ArrayContext) or self.name == "MLP" else ArrayContext(context, self.features, self.scaler)
        # Prediction uses predictor inputs; the target placeholder is zero.
        dataset = Samples(rows.assign(**{self.target: 0.}), ctx, self.name, params, self.features, self.scaler, self.target, self.mean, self.scale)
        from .batches import prepare, passthrough
        prepare(dataset, self.device)
        out = []
        self.model.eval()
        with torch.inference_mode():
            for x, _ in DataLoader(dataset, batch_size=batch_size or params["batch_size"], shuffle=False, collate_fn=passthrough):
                out.append(self.model(x.to(self.device)).cpu().numpy() * self.scale + self.mean)
        return np.concatenate(out) if out else np.array([])

    def save(self, directory):
        from pathlib import Path
        import joblib
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, path / "scaler.joblib")
        if self.name not in NEURAL:
            joblib.dump(self.model, path / "model.joblib")
        else:
            import torch
            torch.save({k: v.detach().cpu() for k, v in self.model.state_dict().items()}, path / "model.pt")
        from profecia.data.master import write_json
        write_json(path / "model.json", dict(name=self.name, params=self.params, features=self.features,
                   target=self.target, mean=getattr(self, "mean", 0.), scale=getattr(self, "scale", 1.), seed=self.seed))


def load_fitted(path, device="cpu"):
    from pathlib import Path
    import json, joblib
    from profecia.models.registry import build
    path = Path(path)
    m = json.loads((path / "model.json").read_text())
    r = Fitted()
    r.__dict__.update(m)
    r.scaler = joblib.load(path / "scaler.joblib")
    if r.name not in NEURAL:
        r.model = joblib.load(path / "model.joblib")
    else:
        import torch
        r.device = device
        n = len(r.features) + (r.name != "MLP")
        r.model = build(r.name, n, r.params, r.seed).to(device)
        r.model.load_state_dict(torch.load(path / "model.pt", map_location=device, weights_only=True))
    return r
