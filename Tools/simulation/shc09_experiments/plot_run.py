#!/usr/bin/env python3
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pyulog import ULog

p=argparse.ArgumentParser()
p.add_argument('--run', required=True); p.add_argument('--out', required=True)
p.add_argument('--title', default=''); a=p.parse_args()
u=ULog(glob.glob(os.path.join(a.run,'*.ulg'))[0]); ev=json.load(open(os.path.join(a.run,'events.json')))
def d(n,mid=0): return [x for x in u.data_list if x.name==n and x.multi_id==mid][0]
def yaw_of(ds,pfx='q'):
    q=np.array([ds.data[f'{pfx}[{i}]'] for i in range(4)])
    return np.degrees(np.unwrap(np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))))
ULOG_WAVE=ev['wave_boot_ms']/1000.0; ULOG_BIAS=ULOG_WAVE-(ev['wave_time']-ev['bias_time'])
CSV=np.genfromtxt(os.path.join(a.run,'servo.csv'),delimiter=',',names=True)
CSV_BIAS=CSV['sim_time_s'][np.argmax(np.abs(CSV['bias_1_deg'])>0.1)]
x_csv=CSV['sim_time_s']-CSV_BIAS; x_wave=ULOG_WAVE-ULOG_BIAS; x_wave_end=ev['wave_end_boot_ms']/1000.0-ULOG_BIAS
att=d('vehicle_attitude'); ta=att.data['timestamp']/1e6-ULOG_BIAS; ya=yaw_of(att)
sp=d('vehicle_attitude_setpoint'); tsp=sp.data['timestamp']/1e6-ULOG_BIAS; ys=yaw_of(sp,'q_d')
diag=d('control_allocator_diagnostics',1); td=diag.data['timestamp']/1e6-ULOG_BIAS
rho=np.array(diag.data['solver_rho']); fb=np.array(diag.data['fallback']).astype(bool)
method=int(d('control_allocator_status',1).data['allocation_method'][0])
tsq=d('vehicle_torque_setpoint',1); tq=tsq.data['timestamp']/1e6-ULOG_BIAS
req=np.array([tsq.data[f'xyz[{i}]'] for i in range(3)]); high=np.array([tsq.data[f'xyz_indi_feedback[{i}]'] for i in range(3)])
av=d('allocation_value'); tav=av.data['timestamp']/1e6-ULOG_BIAS
alloc=np.array([av.data[f'raw_allocated_torque[{i}]'] for i in range(3)])
scale=np.array([av.data[f'torque_setpoint_scale[{i}]'] for i in range(3)])
idx=np.clip(np.searchsorted(tav,tq),0,scale.shape[1]-1)
req_phys=req/scale[:,idx]; high_phys=high/scale[:,idx]; resid=req_phys-alloc
base=abs(ev['bias_deg']); limit=(40.0-base)/40.0
lim_x=(-4,x_wave_end+4)
colors=plt.cm.tab10(np.arange(6))
fig,axs=plt.subplots(6,1,figsize=(15,18),sharex=True,gridspec_kw={'height_ratios':[2.2,1.8,2.2,2.4,1.3,1.5]})
ax=axs[0]; ax.plot(tsp,ys,label='yaw ref',lw=1.6,color='k'); ax.plot(ta,ya,label='yaw actual',lw=1.0,color='tab:blue',alpha=.85)
ax.set_ylabel('yaw [deg]'); ax.legend(loc='upper right'); ax.grid(alpha=.3); ax.set_title(a.title or os.path.basename(a.run))
ax=axs[1]
for i in range(6): ax.plot(x_csv,CSV[f'raw_{i+1}_deg'],color=colors[i],lw=.9,label=f'CS{i+1}')
ax.axhline( 40*limit,color='r',ls='--',lw=1,label=f'limit ±{40*limit:.1f}°')
ax.axhline(-40*limit,color='r',ls='--',lw=1)
ax.set_ylabel('raw servo [deg]'); ax.legend(loc='upper right',ncol=4,fontsize=8); ax.grid(alpha=.3)
ax=axs[2]
for i in range(6):
    ax.plot(x_csv,CSV[f'cmd_{i+1}_deg'],color=colors[i],ls='--',lw=.8)
    ax.plot(x_csv,CSV[f'actual_{i+1}_deg'],color=colors[i],lw=.8)
ax.axhline(40,color='r',ls=':',lw=1); ax.axhline(-40,color='r',ls=':',lw=1)
ax.set_ylabel('joint target(--)/actual [deg]'); ax.grid(alpha=.3)
ax=axs[3]
for i in range(3):
    ax.plot(tq,req_phys[i],color=colors[i],ls='--',lw=.9)
    ax.plot(tav,alloc[i],color=colors[i],lw=1.2)
ax.plot([],[],color='k',ls='--',lw=.9,label='requested'); ax.plot([],[],color='k',lw=1.2,label='allocated')
for i,n in enumerate(['roll','pitch','yaw']): ax.plot([],[],color=colors[i],lw=1.5,label=n)
ax.set_ylabel('torque [Nm]'); ax.legend(loc='upper right',ncol=5,fontsize=8); ax.grid(alpha=.3)
ax=axs[4]
for i in range(3): ax.plot(tq,resid[i],color=colors[i],lw=1.0)
ax.axhline(0,color='k',lw=.6); ax.set_ylabel('residual [Nm]'); ax.grid(alpha=.3)
ax=axs[5]
if method==6:
    ax.plot(td,rho,color='tab:red',lw=1.2); ax.set_ylabel('PCA rho')
    # contiguous fallback runs inside the wave window only
    inw=fb&(td>=x_wave)&(td<=x_wave_end); runs=np.diff(np.r_[False,inw,False].astype(int)); starts=np.where(runs==1)[0]; ends=np.where(runs==-1)[0]
    for s,e in zip(starts,ends): ax.axvspan(td[s],td[min(e,len(td)-1)],color='gray',alpha=.2)
    if inw.any(): ax.plot([],[],color='gray',alpha=.5,label='fallback')
else:
    ax.plot(td,rho,color='tab:gray',lw=1.0); ax.set_ylabel(f'rho (method {method})')
ax.axhline(1,color='k',ls=':',lw=.8); ax.axhline(0,color='k',ls=':',lw=.8); ax.grid(alpha=.3); ax.legend(loc='upper right',fontsize=8)
for ax in axs:
    ax.axvline(0,color='g',ls='--',lw=1); ax.axvline(x_wave,color='m',ls='--',lw=1); ax.axvline(x_wave_end,color='m',ls=':',lw=1)
    for k in range(1,ev['flips']): ax.axvline(x_wave+k*ev['half_period'],color='m',ls=':',lw=.4,alpha=.6)
    ax.set_xlim(*lim_x)
axs[-1].set_xlabel('time since bias engagement [s]  (green: bias, magenta: yaw square wave; shading: PCA fallback inside wave)')
fig.tight_layout(); fig.savefig(a.out,dpi=150); print('saved',a.out)
mw=(td>=x_wave)&(td<=x_wave_end); matt=(ta>=x_wave)&(ta<=x_wave_end)
dsp=ys[np.searchsorted(tsp,ta[matt])]; err=np.abs(np.arctan2(np.sin(np.radians(ya[matt]-dsp)),np.cos(np.radians(ya[matt]-dsp))))
metrics=dict(method=method,bias_deg=ev['bias_deg'],limit=limit,rho_min=float(rho[mw].min()),
  rho_scaled_samples=int(np.sum((rho[mw]>0)&(rho[mw]<1))),fallback_in_wave=int(fb[mw].sum()),
  yaw_err_mean_deg=float(np.degrees(err).mean()),yaw_err_p95_deg=float(np.degrees(np.percentile(err,95))),
  yaw_actual_range=[float(ya[matt].min()),float(ya[matt].max())],yaw_ref_range=[float(dsp.min()),float(dsp.max())],
  raw_cmd_max_deg=float(np.abs(np.array([CSV[f'raw_{i+1}_deg'] for i in range(6)])).max()),
  joint_cmd_max_deg=float(np.abs(np.array([CSV[f'cmd_{i+1}_deg'] for i in range(6)])).max()),
  joint_actual_max_deg=float(np.abs(np.array([CSV[f'actual_{i+1}_deg'] for i in range(6)])).max()))
# torque decomposition at rho min in wave
k=np.where(mw)[0][np.argmin(rho[mw])]; t=td[k]
sc=np.array([np.interp(t,tav,scale[i]) for i in range(3)])
rr=np.array([np.interp(t,tq,req[i]) for i in range(3)])/sc
hh=np.array([np.interp(t,tq,high[i]) for i in range(3)])/sc
aa=np.array([np.interp(t,tav,alloc[i]) for i in range(3)])
pp=hh+rho[k]*(rr-hh)
metrics['scaling_sample']=dict(t_rel_s=float(t),rho=float(rho[k]),scale=sc.tolist(),request_phys_Nm=rr.tolist(),
  high_priority_phys_Nm=hh.tolist(),low_priority_phys_Nm=(rr-hh).tolist(),allocated_phys_Nm=aa.tolist(),
  high_plus_rho_low_Nm=pp.tolist(),residual_Nm=(aa-pp).tolist())
print(json.dumps(metrics,indent=2)); json.dump(metrics,open(os.path.join(a.run,'metrics.json'),'w'),indent=2)
