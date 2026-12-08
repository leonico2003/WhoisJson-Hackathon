"""Diagnóstico CPU sobre errores fuera de muestra del conjunto anterior de Joaquín."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
ARCHIVE = REPO / "runs/gpu_sweep/exp-1206-095628"
NORMALIZERS = np.array([2.6776, 2.0876])

def grid_positions(coarse, fine):
    pos = (fine - coarse[0]) / (coarse[1] - coarse[0])
    if np.any(pos < 0) or np.any(pos > len(coarse)-1):
        raise ValueError("Coordenada fuera de la grilla GFS")
    lower = np.clip(np.floor(pos).astype(int), 0, len(coarse)-2)
    return lower, pos - lower

def regimes(x, static):
    lats, lons = static["wrf_lats"], static["wrf_lons"]
    i, dy = grid_positions(static["gfs_lats"], lats)
    j, dx = grid_positions(static["gfs_lons"], lons)
    def row(k):
        return ((1-dx)[None,None,:,None] * x[:,k[:,None],j[None,:],:]
                + dx[None,None,:,None] * x[:,k[:,None],j[None,:]+1,:])
    wind = (1-dy)[None,:,None,None]*row(i) + dy[None,:,None,None]*row(i+1)
    lat, lon = np.deg2rad(lats.astype(float)), np.deg2rad(lons.astype(float))
    north, east = np.gradient(static["dem"], 6371000*lat, 6371000*lon, edge_order=2)
    east = east / np.cos(lat[:,None])
    dot = wind[...,0]*east + wind[...,1]*north
    lengths = np.hypot(east,north)*np.hypot(wind[...,0],wind[...,1])
    cos = np.divide(dot, lengths, out=np.zeros_like(dot), where=lengths>0)
    return np.digitize(cos, [-np.sqrt(0.5), np.sqrt(0.5)])

def periods():
    with np.load(REPO/"data/train.npz") as train:
        times = train["times"].astype(str)
        x = train["X"][...,2:]
    with np.load(REPO/"data/static.npz") as static:
        weights = json.loads((ARCHIVE/"conjunto.json").read_text())["pesos"]
        scored = np.array([int(t[-2:])%3==0 for t in times])
        for fold,start,end in [("A","2024051600","2024060100"),("B","2024060100","2024061600"),("C","2024061600","2024070100")]:
            rows = np.flatnonzero(scored & (times>=start) & (times<"2024070100"))
            take = times[rows] < end
            errors = sum(w*np.load(ARCHIVE/"preds"/f"{key}__{fold}.npy",mmap_mode="r")[take,...,2:].astype(float)
                         for key,w in weights.items())
            ii = rows[take]
            reg = regimes(x[ii], static)
            hour = np.broadcast_to(np.array([int(t[-2:])//3 for t in times[ii]])[:,None,None],reg.shape)
            yield fold, times[ii], errors, hour, reg

def fit_apply(train, test):
    _, _, e1, h1, r1 = train
    fold, t, err, h, reg = test
    def correct(ids, ids2):
        count = np.bincount(ids.ravel(),minlength=int(max(ids.max(),ids2.max()))+1)
        total = np.stack([np.bincount(ids.ravel(),weights=e1[...,k].ravel(),minlength=len(count)) for k in [0,1]],axis=-1)
        if np.any(count[ids2]==0): raise ValueError("Régimen ausente en ajuste")
        return err - (total / np.maximum(count,1)[:,None])[ids2]
    def rmse(e): return np.sqrt(np.mean(e**2,axis=(0,1,2)))
    base = rmse(err)
    out = {}
    for key,e in [("base",err),("hora",correct(h1,h)),("hora_y_ladera",correct(3*h1+r1,3*h+reg))]:
        v=rmse(e)
        out[key]={"RMSE_U_V":v.tolist(),"delta_score_cuatro_variables":float(np.sum((base-v)/NORMALIZERS)/4)}
    return {"calibracion":train[0],"evaluacion":fold,"horas":len(t),"metricas":out}

if __name__ == "__main__":
    blocks=list(periods())
    ans=[fit_apply(blocks[i],blocks[i+1]) for i in range(len(blocks)-1)]
    text=json.dumps(ans,indent=2)
    (ROOT/"diagnostico_laderas.json").write_text(text,encoding="utf-8")
    print(text)

