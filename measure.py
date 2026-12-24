import datetime as d, json, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
now=d.datetime.utcnow()-d.timedelta(hours=8); c=now.replace(hour=now.hour//6*6)
B=f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{c:%Y%m%d}/{c:%H}/atmos/"
def get(u,h={},t=60):
    a=time.time(); b=urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"SynopticCharts (github.com/krober10nd/SynopticCharts)",**h}),timeout=t).read(); return b,time.time()-a
for prod,f in (("pgrb2sp25","pgrb2s.0p25"),("pgrb2ap5","pgrb2a.0p50")):
    for lead in (6,48):
        L=get(B+f"{prod}/gep01.t{c:%H}z.{f}.f{lead:03d}.idx")[0].decode().splitlines(); at=[int(x.split(":")[1]) for x in L]
        for x,a,b in zip(L,at,at[1:]+[0]):
            if re.search("GUST|TMAX|TMIN|:RH:2 m|:TMP:2 m|[UV]GRD:10 m|APCP|CSNOW|CICEP|CFRZR|CRAIN|CAPE|HLCY",x): print("SIZE",prod,lead,":".join(x.split(":")[3:]),(b-a)//1000,"kB",flush=True)
F="https://nomads.ncep.noaa.gov/cgi-bin/filter_gefs_atmos_0p25s.pl"
V=["GUST","TMAX","TMIN","RH","UGRD","VGRD","APCP","CSNOW","CICEP","CFRZR","CAPE"]; P=["surface","2_m_above_ground","10_m_above_ground","180-0_mb_above_ground"]
for lead in (6,48):
    for m in ["gec00"]+[f"gep{k:02d}" for k in range(1,10)]:
        u=F+f"?dir=%2Fgefs.{c:%Y%m%d}%2F{c:%H}%2Fatmos%2Fpgrb2sp25&file={m}.t{c:%H}z.pgrb2s.0p25.f{lead:03d}"+"".join(f"&var_{v}=on" for v in V)+"".join(f"&lev_{p}=on" for p in P)+"&subregion=&toplat=54&leftlon=229&rightlon=299&bottomlat=20"
        try: b,t=get(u); print("FILTER",lead,m,round(t,1),"s",len(b)//1000,"kB",b.count(b"GRIB\x00\x00"),"records",flush=True)
        except Exception as e: print("FILTER",lead,m,repr(e)[:90],flush=True)
        time.sleep(.6)
for name,p in (("Glen Cove","40.891,-73.651"),("Montauk","41.048,-71.946"),("Seattle","47.61,-122.33"),("Denver","39.74,-104.99"),("Montreal","45.5,-73.6")):
    try:
        b,t=get(f"https://api.weather.gov/alerts/active?point={p}",{"Accept":"application/geo+json"}); j=json.loads(b); print("ALERTS",name,round(t,1),"s",len(j["features"]),flush=True)
        for f in j["features"]:
            q=f["properties"]; print("ALERT",{k:q.get(k) for k in ("event","severity","certainty","urgency","status","messageType","sent","effective","onset","expires","ends","senderName","headline")}, "NWSheadline",q.get("parameters",{}).get("NWSheadline"),"DESC",(q.get("description") or "")[:500].replace("\n"," / "),"INSTR",(q.get("instruction") or "")[:200].replace("\n"," / "),flush=True)
    except urllib.error.HTTPError as e: print("ALERTS",name,e.code,e.read()[:300],flush=True)
