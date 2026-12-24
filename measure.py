import datetime as d, json, urllib.request, urllib.error
UA={"User-Agent":"SynopticCharts (github.com/krober10nd/SynopticCharts)","Accept":"application/geo+json"}
def j(p):
    try: return json.loads(urllib.request.urlopen(urllib.request.Request("https://api.weather.gov"+p,headers=UA),timeout=30).read())
    except urllib.error.HTTPError as e: return {"HTTP":e.code,"detail":json.loads(e.read()).get("detail")}
for name,p in (("Glen Cove","40.891,-73.651"),("Glen Cove S 3km","40.864,-73.651"),("Montauk","41.048,-71.946"),("Montreal","45.5,-73.6"),("Toronto","43.7,-79.42"),("mid-Atlantic","38,-68")):
    q=j("/points/"+p); q=q.get("properties",q); print("OUT points",name,{k:q.get(k) for k in ("HTTP","detail","forecastZone","county","timeZone","cwa","type")},flush=True)
    for t in ("land","public","marine","county"):
        q=j(f"/zones?type={t}&point={p}"); print("OUT zones",name,t,[(f["properties"]["id"],f["properties"]["name"],f["properties"]["type"]) for f in q["features"]] if "features" in q else q,flush=True)
q=j("/alerts/active?point=40.864,-73.651"); print("OUT land alerts",[(f["properties"]["event"],f["properties"]["ends"],f["properties"]["geocode"]) for f in q.get("features",[])] or q,flush=True)
import eccodes as ec
now=d.datetime.utcnow()-d.timedelta(hours=8); c=now.replace(hour=now.hour//6*6)
V=["GUST","TMAX","TMIN","RH","UGRD","VGRD","APCP","CSNOW","CICEP","CFRZR","CRAIN","CAPE"]; P=["surface","2_m_above_ground","10_m_above_ground"]
u=f"https://nomads.ncep.noaa.gov/cgi-bin/filter_gefs_atmos_0p25s.pl?dir=%2Fgefs.{c:%Y%m%d}%2F{c:%H}%2Fatmos%2Fpgrb2sp25&file=gep01.t{c:%H}z.pgrb2s.0p25.f048"+"".join(f"&var_{v}=on" for v in V)+"".join(f"&lev_{p}=on" for p in P)+"&subregion=&toplat=54&leftlon=229&rightlon=299&bottomlat=20"
b=urllib.request.urlopen(u,timeout=60).read(); print("OUT",len(b)//1000,"kB"); at=b.find(b"GRIB")
while at>=0:
    n=int.from_bytes(b[at+8:at+16],"big"); h=ec.codes_new_from_message(b[at:at+n]); g=lambda k:ec.codes_get(h,k); v=ec.codes_get_values(h)
    print("OUT",g("shortName"),g("typeOfLevel"),g("level"),g("stepRange"),g("units"),g("Ni"),g("Nj"),round(v.min(),2),round(v.max(),2),n//1000,"kB",g("latitudeOfFirstGridPointInDegrees"),g("longitudeOfFirstGridPointInDegrees")); at=b.find(b"GRIB",at+n)
