"""Explicit continent classification and land buffer on the native grid.

Natural Earth 1:110m and an operational transcontinental boundary.
Coastal centers outside polygons are recorded for explicit review.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape,Polygon
from shapely.ops import nearest_points
CONTINENTS = ["Africa", "Asia", "Europe", "North_America", "South_America", "Oceania"]
from profecia.data.master import sha256_file as file_hash
ASSETS=Path(__file__).parents[1]/'visualization/assets'
# Operational boundary convention: Urals, Caspian, Caucasus and Turkish straits.
# The convention is saved and displayed in the partition notebook.
EURASIA=[(67,85),(67,69),(60,60),(59,55),(61,51),(55,47),(51,47),(51,42),(44,42),(40,42),(40,41),(30,41),(29,41),(26,40),(26,35)]
EUROPE_SIDE=Polygon([(-30,35),*reversed(EURASIA),(-30,85),(-30,35)])
TRANS={'RUS','KAZ','TUR','GEO','AZE'}

def geometry():
    raw=json.loads((ASSETS/'ne_110m_admin_0_countries.geojson').read_text());pieces={k:[] for k in CONTINENTS+['Antarctica']}
    for f in raw['features']:
        p=f['properties'];g=shapely.make_valid(shape(f['geometry']));c=p['CONTINENT'].replace(' ','_')
        if p['ADM0_A3'] in TRANS:
            pieces['Europe'].append(g.intersection(EUROPE_SIDE));pieces['Asia'].append(g.difference(EUROPE_SIDE))
        elif c in pieces:pieces[c].append(g)
        elif p['ADM0_A3']=='ATF':pieces['Africa'].append(g) # Subantarctic islands under the declared convention.
        else:raise ValueError('Territory has no continent rule: '+p['ADMIN'])
    return {k:shapely.union_all(v) for k,v in pieces.items()}

def classify(lon,lat,geoms=None):
    geoms=geometry() if geoms is None else geoms;pts=shapely.points(lon,lat);out=np.full(len(pts),'WATER',dtype=object)
    for c,g in geoms.items():out[shapely.covers(g,pts)]=c
    return out

def haversine(a,b):
    x1,y1,x2,y2=np.deg2rad([a.x,a.y,b.x,b.y]);return 6371*2*np.arcsin(np.sqrt(np.clip(np.sin((y2-y1)/2)**2+np.cos(y1)*np.cos(y2)*np.sin((x2-x1)/2)**2,0,1)))

def assign_pixels(pixels,geoms=None,overrides=None,max_coast_km=60):
    geoms=geometry() if geoms is None else geoms;p=pixels.copy();p['continent']=classify(p.longitude,p.latitude,geoms);p['assignment']='polygon';p['coast_distance_km']=0.
    overrides={} if overrides is None else {int(k):v for k,v in overrides.items()}
    for i in p.index[p.continent.eq('WATER')]:
        point=shapely.Point(p.at[i,'longitude'],p.at[i,'latitude']);choices=[]
        for name,g in geoms.items():
            near=nearest_points(point,g)[1];choices.append((float(haversine(point,near)),name))
        distance,name=min(choices);p.at[i,'coast_distance_km']=distance
        if distance<=max_coast_km:p.at[i,'continent']=name;p.at[i,'assignment']='coastal_nearest_polygon'
        else:p.at[i,'continent']='UNRESOLVED';p.at[i,'assignment']='requires_review'
    for pixel,name in overrides.items():
        if name not in CONTINENTS+['Antarctica']:raise ValueError('Continente de override desconocido')
        p.loc[p.pixel_id.eq(pixel),['continent','assignment']]=[name,'manual_override']
    return p

def grid():
    ids=np.arange(360*720);return ids, -180+(ids%720)*.5,89.5-(ids//720)*.5

def land_adjacency(labels,land,geoms):
    """Eight-neighbor land graph with ocean-crossing edges removed.

    Simplified polygon geometry limits coastal precision.
    """
    from scipy.sparse import coo_matrix
    ids,lon,lat=grid();union=shapely.union_all(list(geoms.values()));shapely.prepare(union);src=[];dst=[]
    # Check each edge once; longitude wraps around the grid.
    for dr,dc in [(0,1),(1,-1),(1,0),(1,1)]:
        rr=ids//720+dr;cc=(ids%720+dc)%720;j=rr*720+cc
        ok=(rr<360)&land
        ix=ids[ok];jj=j[ok];keep=land[jj];ix=ix[keep];jj=jj[keep]
        # Split antimeridian edges into locally continuous segments.
        cross=np.abs(lon[ix]-lon[jj])>180
        valid=np.zeros(len(ix),bool)
        ordinary=~cross
        segments=shapely.linestrings(np.stack([np.column_stack([lon[ix[ordinary]],lat[ix[ordinary]]]),np.column_stack([lon[jj[ordinary]],lat[jj[ordinary]]])],axis=1))
        valid[ordinary]=shapely.covers(union,segments)
        if cross.any():
            a=ix[cross];b=jj[cross];mid=(lat[a]+lat[b])/2
            side=np.where(lon[a]>0,180.,-180.)
            sa=shapely.linestrings(np.stack([np.column_stack([lon[a],lat[a]]),np.column_stack([side,mid])],axis=1))
            sb=shapely.linestrings(np.stack([np.column_stack([-side,mid]),np.column_stack([lon[b],lat[b]])],axis=1))
            valid[cross]=shapely.covers(union,sa)&shapely.covers(union,sb)
        src.extend(ix[valid]);dst.extend(jj[valid])
    a=np.asarray(src,int);b=np.asarray(dst,int);return coo_matrix((np.ones(2*len(a),np.int8),(np.r_[a,b],np.r_[b,a])),shape=(259200,259200)).tocsr()

def land_buffer(test_ids,graph,steps=2):
    reached=np.zeros(graph.shape[0],bool);reached[np.asarray(test_ids,int)]=True;original=reached.copy()
    for _ in range(steps):reached |= graph.dot(reached.astype(np.int8))>0
    return reached & ~original

def cartography_metadata():return dict(source='Natural Earth admin_0_countries 1:110m',url='https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_110m_admin_0_countries.geojson',sha256=file_hash(ASSETS/'ne_110m_admin_0_countries.geojson'),eurasia_line=EURASIA,transcontinental=sorted(TRANS),coastal_rule='nearest polygon <=60km, all assignments exported for review; unresolved stops publication',islands='Natural Earth CONTINENT; ATF assigned Africa; transcontinental splits documented',buffer='two 8-neighbor land-connected layers; edges crossing sea forbidden; native grid restricted to eligible pixels; noneligible cells stop propagation; never nearest eligible pixels')
