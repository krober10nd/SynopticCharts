import time, urllib.request, datetime as d
U="https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
now=d.datetime.utcnow()-d.timedelta(hours=6); c=now.replace(hour=now.hour//6*6)
P=[1000,975,950,925,900,850,800,750,700,650,500]
N=["HGT","TMP","SPFH","UGRD","VGRD","PRMSL","PRES","GUST","CAPE","APCP"]
L=[f"{p}_mb" for p in P]+["mean_sea_level","surface","2_m_above_ground","10_m_above_ground"]
def get(names,levels,lead):
    u=f"{U}?dir=%2Fgfs.{c:%Y%m%d}%2F{c:%H}%2Fatmos&file=gfs.t{c:%H}z.pgrb2.0p25.f{lead:03d}"+"".join(f"&var_{n}=on" for n in names)+"".join(f"&lev_{l}=on" for l in levels)+"&subregion=&toplat=60&leftlon=223&rightlon=304&bottomlat=14"
    t=time.time()
    try: b=urllib.request.urlopen(u,timeout=90).read(); return round(time.time()-t,1),round(len(b)/1e6,1),b.count(b"GRIB\x00\x00")
    except Exception as e: return round(time.time()-t,1),repr(e)[:60],0
C=["LCDC","MCDC","HCDC"]; CL=["low_cloud_layer","middle_cloud_layer","high_cloud_layer"]
for k in range(8):
    lead=6+6*k
    for name,a in (("without",(N,L)),("with",(N+C,L+CL)),("only cloud",(C,CL))):
        print("TIMING",lead,name,*get(*a,lead),flush=True); time.sleep(2.5)
