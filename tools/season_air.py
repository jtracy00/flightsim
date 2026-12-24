"""How hazy the air is through the year, for src/season.ts AIR (WORKPLAN Phase 18.1): monthly quartiles of the daily mean aerosol
optical depth at 500 nm and its Angstrom exponent, from NOAA SURFRAD files (public domain, gml.noaa.gov/aftp/g-rad/surfrad/aod/
<site>/<year>/<site>_YYYYMMDD.aod) lying in one folder. The table holds (p25 + p50) / 2, smoothed 1-2-1 over the months.
  python3 -I tools/season_air.py <folder>
"""
import sys,glob,os,statistics as st,math
d=sys.argv[1]
for s in ("tbl","psu"):
    print(s,"month n  p25 p50 p75 (aod500)  angstrom")
    M={m:[] for m in range(1,13)}
    for f in glob.glob(f"{d}/{s}_*.aod"):
        L=open(f,errors="replace").read().splitlines()
        try:
            w=[float(x) for x in L[2].split()[:5]]; v=[float(x) for x in L[3].split()[:5]]
            n=int(L[3].split("--")[1].split()[0])
            i5=min(range(5),key=lambda i:abs(w[i]-500)); i8=min(range(5),key=lambda i:abs(w[i]-868))
            if n<15 or v[i5]<=0 or v[i8]<=0: continue
            M[int(os.path.basename(f)[8:10])].append((v[i5],math.log(v[i5]/v[i8])/math.log(w[i8]/w[i5])))
        except Exception: continue
    for m,x in M.items():
        a=sorted(q[0] for q in x)
        if len(a)>3: print(f"{m:3d} {len(a):3d}  {a[len(a)//4]:.3f} {st.median(a):.3f} {a[3*len(a)//4]:.3f}  {st.median(q[1] for q in x):.2f}")
