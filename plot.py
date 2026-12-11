import json, sys
import plotly.graph_objects as go
from pathlib import Path
rows=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else 'results.json').read_text())['benchmarks']
data={'CPU':{},'GPU':{}}
for r in rows:
    if r.get('error_occurred') or r.get('run_type')=='aggregate': continue
    parts=r['name'].split('/')
    if parts[0] not in data: continue
    t=r['real_time'] if parts[0]=='GPU' else r['cpu_time']
    data[parts[0]].setdefault(int(parts[1]),[]).append(t*{'ns':1e-6,'us':1e-3,'ms':1,'s':1000}[r['time_unit']])
from statistics import median
for k in data: data[k]={n:median(v) for n,v in data[k].items()}
f=go.Figure()
for k,d in data.items():
    ns=sorted(d); f.add_scatter(x=ns,y=[d[n] for n in ns],name=k,mode='lines+markers')
f.update_layout(title='Real complexity',xaxis_type='log',yaxis_type='log',xaxis_title='N',yaxis_title='Time, ms'); f.write_html('complexity.html')
ns=sorted(data['CPU'].keys() & data['GPU'].keys()); ns=[n for n in ns if data['GPU'][n]>0]
f=go.Figure(go.Scatter(x=ns,y=[data['CPU'][n]/data['GPU'][n] for n in ns],mode='lines+markers')); f.add_hline(y=1); f.update_layout(title='Speedup',xaxis_type='log',yaxis_type='log',xaxis_title='N',yaxis_title='CPU / GPU'); f.write_html('speedup.html')
