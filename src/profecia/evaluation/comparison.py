"""Compare saved predictions on identical pixel-date support, one case at a time."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import FuncFormatter

MODEL_ORDER = ('RF', 'HGB', 'MLP', 'CNN1D', 'CNN2D', 'LSTM', 'CONVLSTM')
MODEL_COLORS = dict(zip(MODEL_ORDER, (
    '#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#7F3C8D')))
BASE_COLUMNS = ('sample_id', 'pixel_id', 'time', 'latitude', 'longitude', 'observed')


def _metrics(y, prediction, weights):
    error = prediction - y
    denominator = weights.sum()
    observed_mean = np.sum(weights * y) / denominator
    mse = np.sum(weights * error * error) / denominator
    sst = np.sum(weights * (y - observed_mean) ** 2)
    return dict(n=len(y), mae=np.sum(weights * np.abs(error)) / denominator,
                mse=mse, rmse=np.sqrt(mse), bias=np.sum(weights * error) / denominator,
                r2=1 - np.sum(weights * error * error) / sst if len(y) > 1 and sst > 1e-12 else np.nan)


def _layout(count):
    cols = min(4, count)
    return math.ceil(count / cols), cols


def _extent(pixels):
    """Find the shortest longitude arc, retaining dateline-adjacent land together."""
    lon = np.unique(np.mod(pixels.longitude.to_numpy(float), 360.))
    if len(lon) == 1:
        start = lon[0]
    else:
        gaps = np.diff(np.r_[lon, lon[0] + 360.])
        start = lon[(np.argmax(gaps) + 1) % len(lon)]
    wrapped = start + np.mod(pixels.longitude.to_numpy(float) - start, 360.)
    center = (wrapped.min() + wrapped.max()) / 2
    offset = 360 * np.floor((center + 180) / 360)
    wrapped -= offset
    width = max(float(np.ptp(wrapped)), .5)
    south, north = pixels.latitude.min(), pixels.latitude.max()
    margin_x = max(3., width * .06)
    margin_y = max(3., (north - south) * .06)
    limits = (wrapped.min() - margin_x, wrapped.max() + margin_x,
              max(-90., south - margin_y), min(90., north + margin_y))
    return wrapped, limits


@lru_cache(maxsize=1)
def _land_rings():
    asset = Path(__file__).resolve().parents[1] / 'visualization/assets/ne_110m_land.geojson'
    data = json.loads(asset.read_text())
    rings = []
    for feature in data['features']:
        geometry = feature['geometry']
        polygons = geometry['coordinates'] if geometry['type'] == 'MultiPolygon' else [geometry['coordinates']]
        for polygon in polygons:
            if polygon:
                rings.append(np.asarray(polygon[0], float))
    return tuple(rings)


def _background(ax, limits):
    west, east, south, north = limits
    center = (west + east) / 2
    ax.set_facecolor('#e4f0f5')
    for ring in _land_rings():
        xs = np.rad2deg(np.unwrap(np.deg2rad(ring[:, 0])))
        xs += 360 * round((center - (xs.min() + xs.max()) / 2) / 360)
        ys = ring[:, 1]
        if ys.max() < south or ys.min() > north:
            continue
        for shift in (-360, 0, 360):
            x = xs + shift
            if x.max() >= west and x.min() <= east:
                ax.fill(x, ys, color='#e5e2db', edgecolor='#a9a69f', linewidth=.35, zorder=0)
    ax.set(xlim=(west, east), ylim=(south, north), xlabel='Longitude', ylabel='Latitude')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{180. if value > 0 and abs((value + 180) % 360) < 1e-8 else (value + 180) % 360 - 180:g}°'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}°'))
    ax.set_aspect('equal', adjustable='box')
    ax.tick_params(labelsize=8)


@dataclass
class CaseComparison:
    case: str
    target: str
    models: tuple
    frame: pd.DataFrame
    summary: pd.DataFrame
    by_time: pd.DataFrame
    support: pd.DataFrame
    sources: dict
    weighted: bool

    def scatter(self):
        """Shared axes/density scale; annotations use every common finite pair."""
        n = len(self.models)
        rows, cols = _layout(n + 1)
        fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows),
                                 squeeze=False, layout='constrained')
        y = self.frame.observed.to_numpy(float)
        prediction = [self.frame[model].to_numpy(float) for model in self.models]
        lower = min(float(y.min()), *(float(values.min()) for values in prediction))
        upper = max(float(y.max()), *(float(values.max()) for values in prediction))
        span = max(upper - lower, .1)
        lower -= span * .025
        upper += span * .025
        plots = []
        values = self.summary.set_index('model')
        for ax, model, pred in zip(axes.flat, self.models, prediction):
            points = ax.hexbin(y, pred, gridsize=65, extent=(lower, upper, lower, upper),
                              mincnt=1, cmap='viridis', norm=LogNorm(), linewidths=0, rasterized=True)
            plots.append(points)
            ax.plot([lower, upper], [lower, upper], '--', color='.25', lw=1)
            row = values.loc[model]
            ax.text(.035, .965, f"R² = {row.r2:.3f}\nRMSE = {row.rmse:.3f}\nN = {int(row.n):,}",
                    transform=ax.transAxes, ha='left', va='top', fontsize=10,
                    bbox=dict(facecolor='white', edgecolor='.7', alpha=.93, boxstyle='round,pad=.35'))
            ax.set(title=model, xlabel=f'Observed {self.target}', ylabel=f'Predicted {self.target}',
                   xlim=(lower, upper), ylim=(lower, upper))
            ax.set_aspect('equal', adjustable='box')
            ax.tick_params(labelsize=9)
        peak = max(2., max(float(plot.get_array().max()) for plot in plots))
        for plot in plots:
            plot.set_norm(LogNorm(vmin=1, vmax=peak))
        ax = axes.flat[n]
        ax.axis('off')
        ranking = self.summary.sort_values('rmse')
        cells = [[row.model, f'{row.rmse:.3f}', f'{row.r2:.3f}'] for row in ranking.itertuples()]
        table = ax.table(cellText=cells, colLabels=['Model', 'RMSE', 'R²'],
                         loc='center', cellLoc='center', colWidths=[.40, .27, .27])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 1.8)
        for (row, _), cell in table.get_celld().items():
            cell.set_edgecolor('white')
            cell.set_facecolor('#dce9ef' if row == 0 else '#f0f3f5')
        ax.set_title('Ranking by RMSE', pad=12)
        for unused in list(axes.flat)[n + 1:]:
            unused.set_visible(False)
        fig.colorbar(plots[0], ax=list(axes.flat)[:n], shrink=.8, pad=.025,
                     label='Observations per hexagon · shared logarithmic scale')
        fig.suptitle(f'{self.case.replace("_", " ")} · observed vs predicted {self.target}\n'
                     f'Identical finite pixel-date pairs · {"area-weighted" if self.weighted else "equal-observation"} metrics',
                     fontsize=15)
        return fig

    def rmse_maps(self):
        """Per-pixel temporal RMSE with one extent and full-range color scale."""
        index = ['pixel_id', 'latitude', 'longitude']
        pixels = self.frame[index].drop_duplicates('pixel_id').set_index('pixel_id')
        y = self.frame.observed.to_numpy(float)
        table = self.frame[['pixel_id']].copy()
        for model in self.models:
            table[model] = (self.frame[model].to_numpy(float) - y) ** 2
        errors = np.sqrt(table.groupby('pixel_id')[list(self.models)].mean())
        pixels = pixels.join(errors).reset_index()
        wrapped, limits = _extent(pixels)
        latitude = pixels.latitude.to_numpy(float)
        # The source package uses aligned 0.5-degree cells; map cells preserve that size.
        side = .5
        nx = int(round(np.ptp(wrapped) / side)) + 1
        ny = int(round(np.ptp(latitude) / side)) + 1
        ix = np.rint((wrapped - wrapped.min()) / side).astype(int)
        iy = np.rint((latitude - latitude.min()) / side).astype(int)
        if not (np.allclose(wrapped, wrapped.min() + ix * side, atol=1e-6)
                and np.allclose(latitude, latitude.min() + iy * side, atol=1e-6)):
            raise ValueError('RMSE maps require the package 0.5-degree grid')
        xe = wrapped.min() - side / 2 + np.arange(nx + 1) * side
        ye = latitude.min() - side / 2 + np.arange(ny + 1) * side
        maximum = max(float(errors.max().max()), 1e-8)
        norm = Normalize(vmin=0, vmax=maximum)
        rows, cols = _layout(len(self.models))
        panel_height = min(5.2, max(2.5, 4.8 * (limits[3] - limits[2]) / (limits[1] - limits[0]) + .7))
        fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, panel_height * rows),
                                 squeeze=False, layout='compressed')
        summary = self.summary.set_index('model')
        for ax, model in zip(axes.flat, self.models):
            _background(ax, limits)
            grid = np.full((ny, nx), np.nan)
            grid[iy, ix] = pixels[model].to_numpy()
            plot = ax.pcolormesh(xe, ye, np.ma.masked_invalid(grid), cmap='RdYlGn_r', norm=norm,
                                 shading='flat', rasterized=True, zorder=2)
            ax.set_title(f'{model} · overall RMSE = {summary.loc[model, "rmse"]:.3f}', fontsize=11)
        for ax in list(axes.flat)[len(self.models):]:
            ax.set_visible(False)
        fig.colorbar(plot, ax=list(axes.flat)[:len(self.models)], shrink=.8, pad=.025,
                     label=f'Per-pixel RMSE ({self.target}) · green = lower; red = higher')
        fig.suptitle(f'{self.case.replace("_", " ")} · temporal RMSE at each pixel\n'
                     'Identical pixel-date support · shared full-range scale across models', fontsize=15)
        return fig

    def temporal(self):
        """Continent mean, signed mean error and per-date RMSE on shared support."""
        fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True,
                                 gridspec_kw={'height_ratios': [2, 1, 1]}, layout='constrained')
        first = self.by_time[self.by_time.model.eq(self.models[0])].sort_values('time')
        axes[0].plot(first.time, first.observed_mean, color='black', lw=2.8,
                     marker='o', ms=3, label='Observed', zorder=10)
        for i, model in enumerate(self.models):
            g = self.by_time[self.by_time.model.eq(model)].sort_values('time')
            color = MODEL_COLORS.get(model, f'C{i % 10}')
            axes[0].plot(g.time, g.predicted_mean, label=model, color=color, lw=1.6)
            axes[1].plot(g.time, g.bias, color=color, lw=1.5)
            axes[2].plot(g.time, g.rmse, color=color, lw=1.5)
        axes[1].axhline(0, color='.3', ls='--', lw=1)
        axes[0].set(ylabel=f'Mean {self.target}', title='Observed and estimated spatial means')
        axes[1].set(ylabel=f'Bias ({self.target})', title='Mean prediction − observation')
        axes[2].set(ylabel=f'RMSE ({self.target})', xlabel='Date', title='Pixel-level prediction error at each date')
        handles, labels = axes[0].get_legend_handles_labels()
        axes[0].legend(handles, labels, ncol=4, fontsize=9, loc='best')
        for ax in axes:
            ax.grid(alpha=.22)
        fig.suptitle(f'{self.case.replace("_", " ")} · temporal reconstruction\n'
                     f'{"Area-weighted" if self.weighted else "Equal-pixel"} means · identical finite pixel-date support', fontsize=15)
        return fig


def compare_case(prediction_dirs, *, weighted=False):
    """Read each selected Parquet once; align observations and compute small summaries.

    Source model/master/split directories are provenance, not input dependencies.
    Only prediction.json and predictions.parquet are needed to compare saved outputs.
    """
    directories = [Path(p).expanduser().resolve() for p in prediction_dirs]
    if not directories:
        raise ValueError('Select at least one saved prediction directory')
    frames, metadata, sources = {}, [], {}
    counts = {}
    for folder in directories:
        info = json.loads((folder / 'prediction.json').read_text())
        model = info.get('model_label', info['model'])
        if model in frames:
            raise ValueError(f'Duplicate model label: {model}; select one prediction per case/model')
        frame = pd.read_parquet(folder / 'predictions.parquet', columns=[*BASE_COLUMNS, 'prediction'])
        if frame.sample_id.isna().any() or frame.sample_id.duplicated().any():
            raise ValueError(f'Missing or duplicate observation IDs: {folder}')
        counts[model] = dict(available=len(frame), finite=int((np.isfinite(frame.observed) & np.isfinite(frame.prediction)).sum()))
        frame = frame[np.isfinite(frame.observed) & np.isfinite(frame.prediction)].copy()
        if frame.empty:
            raise ValueError(f'No finite observed/predicted pairs: {folder}')
        frame['time'] = pd.to_datetime(frame.time)
        for name in ['pixel_id', 'time', 'latitude', 'longitude']:
            if frame[name].isna().any():
                raise ValueError(f'Missing {name}: {folder}')
        frames[model] = frame.set_index('sample_id')
        metadata.append(info)
        sources[model] = str(folder)
    signatures = {(i['case'], i['master_directory'], i['split_directory'],
                   i.get('role', 'TEST'), i['target'], i.get('mode'), i.get('identity', {}).get('split_id')) for i in metadata}
    if len(signatures) != 1:
        raise ValueError('Compare the same case, master, split identity, target and role')
    case, _, _, role, target, _, _ = next(iter(signatures))
    common = next(iter(frames.values())).index
    for frame in frames.values():
        common = common.intersection(frame.index, sort=False)
    common = common.sort_values()
    if common.empty:
        raise ValueError('The selected models have no common finite pixel-date pairs')
    models = tuple([m for m in MODEL_ORDER if m in frames] + sorted(set(frames) - set(MODEL_ORDER)))
    reference = frames[models[0]].loc[common]
    frame = reference.drop(columns='prediction').copy()
    for model in models:
        current = frames[model].loc[common]
        for name in ['pixel_id', 'time']:
            if not np.array_equal(reference[name], current[name]):
                raise ValueError(f'Observation-ID alignment conflict in {name}: {model}')
        for name in ['latitude', 'longitude', 'observed']:
            if not np.allclose(reference[name], current[name], rtol=0, atol=1e-6):
                raise ValueError(f'Conflicting {name} for the same observation IDs: {model}')
        frame[model] = current.prediction.to_numpy()
    frame = frame.reset_index()
    weights = np.maximum(np.cos(np.radians(frame.latitude.to_numpy(float))), 1e-8) if weighted else np.ones(len(frame))
    y = frame.observed.to_numpy(float)
    summary, by_time, support = [], [], []
    groups = frame.groupby('time', sort=True).indices
    for model in models:
        pred = frame[model].to_numpy(float)
        summary.append(dict(case=case, model=model, role=role, pixels=frame.pixel_id.nunique(),
                            dates=frame.time.nunique(), full_n=counts[model]['finite'],
                            support='shared finite pixel-date pairs', **_metrics(y, pred, weights)))
        support.append(dict(case=case, model=model, **counts[model], used=len(frame),
                            excluded_from_common=counts[model]['finite'] - len(frame)))
        for date, ix in groups.items():
            w = weights[ix]
            by_time.append(dict(case=case, model=model, time=date,
                                observed_mean=np.average(y[ix], weights=w),
                                predicted_mean=np.average(pred[ix], weights=w),
                                **_metrics(y[ix], pred[ix], w)))
    return CaseComparison(case, target, models, frame, pd.DataFrame(summary),
                          pd.DataFrame(by_time), pd.DataFrame(support), sources, bool(weighted))
