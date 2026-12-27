import json, sys, hashlib
from pathlib import Path
import numpy as np
import torch, onnx, onnxruntime as ort
from fpm.student_symmetry import mirror_actions,mirror_student_observation,mirror_fpm_state,mirror_feet
root=Path(sys.argv[1])
inputs=Path(sys.argv[2])
bundle=root/'sim_bundle'
meta=json.loads((bundle/'manifest.json').read_text())
for name,item in meta['weights'].items():
    assert hashlib.sha256((bundle/name).read_bytes()).hexdigest()==item['sha256']
    if name.startswith('student_'):
        assert hashlib.sha256(Path(sys.argv[3]).read_bytes()).hexdigest()==item['sha256']
for name in ['actor_verification','foothold_verification']:
    assert meta[name]['max_python_error']==meta[name]['max_mirror_error']==0, meta[name]
out=root/'onnx_cpu';out.mkdir(exist_ok=True)
opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
checks={}
torch.manual_seed(611)
for key,shapes,names,outputs in [('actor',[(1,299)],['obs'],['action']),('foothold_predictor',[(1,70)],['state'],['feet']),('bev_sru',[(1,8,2,21,23),(1,8,99)],['coarse','history'],['height','support'])]:
    model=torch.jit.load(str(root/'sim_bundle'/(key+'.ts')),map_location='cpu').eval()
    args=tuple(torch.randn(x) for x in shapes);path=out/(key+'.onnx')
    exporter=model
    if key=="bev_sru":
        from deploy.stepjepa.export_bundle import BEVInference
        from fpm.bev_sru import load_frozen_bev
        exporter=BEVInference(load_frozen_bev(root/"sim_bundle/bev_sru_checkpoint.pt","cpu")).eval()
    torch.onnx.export(exporter,args,str(path),input_names=names,output_names=outputs,opset_version=17,dynamo=False)
    onnx.checker.check_model(str(path));session=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    def run(args):return session.run(None,{k:x.numpy() for k,x in zip(names,args)})
    errors=[];mirrors=[]
    for _ in range(32):
        x=tuple(torch.randn(s) for s in shapes);ref=model(*x);res=run(x)
        for y,z in zip(ref if isinstance(ref,tuple) else (ref,),res):errors.append(float(np.abs(y.detach().numpy()-z).max()))
        if key!='bev_sru':
            mx=mirror_fpm_state(x[0]) if key=='foothold_predictor' else mirror_student_observation(x[0],'elev_support')
            my=(mirror_feet if key=='foothold_predictor' else mirror_actions)(torch.from_numpy(res[0]))
            mirrors.append(float(np.abs(run((mx,))[0]-my.numpy()).max()))
    checks[key]={'ts_ort_max':max(errors),'ort_mirror_max':max(mirrors,default=None),'samples':32}
    print(key,checks[key],flush=True)
    checks[key]["abs_lt_1e_5"]=max(errors)<1e-5
    assert np.isfinite(errors+mirrors).all() and max(mirrors,default=0)==0
    if key=='actor':
        # Replay identical real inputs with each model's own TorchScript reference.
        replay=[]; mirror=[]
        with torch.inference_mode():
            for p in sorted(inputs.glob('inputs_*.npz')):
                frames=torch.from_numpy(np.load(p)['x']).float()
                flipped=mirror_student_observation(frames,'elev_support')
                for x,mx in zip(frames.split(1), flipped.split(1)):
                    y=torch.from_numpy(run((x,))[0])
                    replay.append((model(x)-y).abs().max().item())
                    mirror.append((torch.from_numpy(run((mx,))[0])-mirror_actions(y)).abs().max().item())
        assert len(replay)==4500 and np.isfinite(replay+mirror).all()
        checks[key].update(replay_max=max(replay),replay_mirror_max=max(mirror),replay_frames=len(replay))
        print('replay',checks[key],flush=True)
        assert max(replay)<1e-5 and max(mirror)==0
    else:
        assert max(errors)<1e-5
    checks[key]['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()

# Reconstruct the inputs from recorded sensors with each candidate's own
# closed-loop action history. Compare on identical inputs to isolate export error.
from deploy import g1
g1.BUNDLE = bundle
sample = Path(g1.__file__).parent / "sample"
config = json.loads((sample / "summary.json").read_text())
inference = g1.Inference("cpu", config["delay"], fast=False)


def compare(module, name):
    session = ort.InferenceSession(str(out / (name + ".onnx")), opts, providers=["CPUExecutionProvider"])
    record = checks[name]
    record.update(sensor_frames=0, sensor_max=0.)

    def checked(*args):
        reference = module(*args)
        actual = session.run(None, {spec.name: x.numpy() for spec, x in zip(session.get_inputs(), args)})
        expected = reference if isinstance(reference, tuple) else (reference,)
        assert len(expected) == len(actual)
        for y, z in zip(expected, actual):
            assert y.shape == z.shape and z.dtype == np.float32
            err = float(np.max(np.abs(y.numpy() - z)))
            assert np.isfinite(err)
            record["sensor_max"] = max(record["sensor_max"], err)
        record["sensor_frames"] += 1
        return reference
    return checked


for attr, name in [("actor", "actor"), ("foothold", "foothold_predictor"), ("reconstructor", "bev_sru")]:
    setattr(inference.runtime, attr, compare(getattr(inference.runtime, attr), name))
with torch.inference_mode(), np.load(sample / "rollout.npz", allow_pickle=False) as saved:
    trace = dict(saved)
    for i, q in enumerate(trace["qpos"]):
        state = g1.State(g1.rotation(q[3:7]), *[trace[k][i] for k in ("angular", "linear", "q", "dq")])
        command = trace["command"][i] if "command" in trace else config["command"]
        inference.step(trace["metres"][i], state, command)
for key, record in checks.items():
    print("sensor replay", key, record, flush=True)
    assert record["sensor_frames"] == config["steps"] and record["sensor_max"] < 1e-5
tmp=out/'checks.tmp'
tmp.write_text(json.dumps(checks,indent=2,allow_nan=False))
tmp.replace(out/'checks.json')
