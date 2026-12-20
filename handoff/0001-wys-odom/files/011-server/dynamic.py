"""G1 odometry audit. No motion client, policy, estimator, camera or command publisher."""
import gc, hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

ROOT = Path.cwd().resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from deploy import shared_sensors as sh
from deploy import sdk2_state
TOPIC, CHILD, NIC = '/dog_odom', 'robot_center', 'enP8p1s0'
N = 3000
BINARY = ROOT / 'outputs/sdk2/stepjepa_state'
now = time.monotonic
raw_type = np.dtype([
    ('callback', 'f8'), ('ros_ns', 'i8'), ('header_ns', 'i8'),
    ('frame', 'U64'), ('child', 'U64'), ('xyz', 'f8', 3), ('xyzw', 'f8', 4),
    ('linear', 'f8', 3), ('omega', 'f8', 3), ('pose_cov','f8',36), ('twist_cov','f8',36),
    ('write_id','i8'), ('host_mono','f8'), ('shm_header','f8'), ('shm_child','U32'),
    ('shm_linear','f8',3), ('done','f8')])
sample_type = np.dtype([
    ('t','f8'), ('host_mono','f8'), ('shm_header','f8'), ('child','U32'),
    ('linear','f8',3), ('robot', sh.ROBOT_SLOT_DTYPE), ('end','f8')])

def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)

def save(path, array):
    with (OUT/path).open('xb') as f:
        np.save(f, array, allow_pickle=False)

def write(path, data):
    with (OUT/path).open('x') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def vec(v):
    return (v.x, v.y, v.z)

def sample(path):
    # Separate process. No ROS initialization, SDK, model or synthetic camera here.
    import signal
    def interrupted(*args):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    out = np.zeros(N, sample_type)
    n = 0
    try:
        with sh.SharedSensorsReader(path) as rd:
            wait = now()
            while True:
                snap, odom = rd.read_robot(now()), rd.read_odom()
                require(not snap.error_kind, snap.error_msg)
                if snap.current is not None and odom is not None:
                    break
                require(now()-wait < 16, 'No LowState or odometry')
                time.sleep(.005)
            start = now()
            for i in range(N):
                time.sleep(max(0, start+i*.020-now()))
                t = now()
                snap, o = rd.read_robot(t), rd.read_odom()
                r = snap.current
                require(r is not None and not snap.error_kind and o is not None, 'Missing input')
                row = out[i]
                row['t'], row['end'] = t, now()
                row['host_mono'], row['shm_header'] = o.host_mono, o.recv
                row['child'], row['linear'] = o.child_frame, o.linear
                for key in sh.ROBOT_SLOT_DTYPE.names:
                    if key != 'pad':
                        row['robot'][key] = getattr(r, key)
                n += 1
                require(r.mode_machine == 5 and r.mode_pr == 0 and r.n_motor >= 29, 'Unexpected LowState mode')
                require(o.child_frame == CHILD and np.isfinite(o.linear).all(), 'Invalid odometry')
                require(r.has_accel and all(np.isfinite(x).all() for x in (r.q, r.dq, r.quat, r.accel, r.gyro)),
                        'Missing acceleration or non-finite LowState')
                require(abs(np.linalg.norm(r.quat)-1) < .02, 'Invalid pelvis quaternion')
                require(-sh.CLOCK_LEAD_TOLERANCE <= t-o.host_mono <= .060, 'Odometry age out of range')
                require(-sh.CLOCK_LEAD_TOLERANCE <= t-r.recv <= .020, 'LowState age out of range')
                if n == 1:
                    print('DYNAMIC_RECORDING_STARTED 60s | read-only observation only', flush=True)
                elif n % 500 == 0:
                    print('READ_ONLY_SAMPLES', n, '/', N, flush=True)
    finally:
        save('samples.npy', out[:n])

class GraphGuard:
    """Check pre-existing endpoints for continuity. A GID is not proof of ownership."""
    def __init__(self, meta):
        self.meta = meta
        self.baseline = None

    def check(self, node):
        meta = self.meta
        meta['graph_checks'] += 1
        def info(topic):
            return [dict(name=p.node_name, namespace=p.node_namespace, type=p.topic_type,
                         gid=bytes(p.endpoint_gid).hex())
                    for p in node.get_publishers_info_by_topic(topic)]
        cmds, odom = info('/lowcmd'), info(TOPIC)
        local = sum(p.topic_name == '/lowcmd' for p in node.publishers)
        meta.update(lowcmd_last=len(cmds), lowcmd_endpoints_last=cmds,
                    own_lowcmd_last=local, odom_last=odom, graph_last_mono=now())
        require(local == 0, 'Unexpected local command publisher')
        require(node.count_publishers('/lowcmd') == len(cmds), 'Inconsistent /lowcmd graph')
        require(len(cmds) <= 1, 'Multiple /lowcmd publishers')
        require(len(odom) == 1 and odom[0]['type'] == 'nav_msgs/msg/Odometry',
                'Expected exactly one /dog_odom Odometry publisher')
        for e in cmds + odom:
            require(any(bytes.fromhex(e['gid'])), 'Missing publisher GID')
        if cmds:
            e = cmds[0]
            require(e['type'] in ('unitree_hg/msg/LowCmd', 'unitree_hg::msg::dds_::LowCmd_'),
                    'Unexpected /lowcmd type')
            require(e['name'] != node.get_name() and 'stepjepa' not in
                    (e['namespace'] + '/' + e['name']).lower(), 'Unexpected recorder or StepJEPA publisher')
        if self.baseline is None:
            self.baseline = (cmds, odom)
            meta.update(lowcmd_start=len(cmds), lowcmd_endpoints_start=cmds,
                        odom_start=odom[0], graph_start_mono=now())
        require(cmds == self.baseline[0], 'Changed /lowcmd endpoints')
        require(odom == self.baseline[1], 'Changed /dog_odom endpoint')


def capture(path):
    import rclpy
    from nav_msgs.msg import Odometry
    original_create, original_spin = rclpy.create_node, rclpy.spin
    raw = np.zeros(18000, raw_type)
    meta = dict(gc_enabled=gc.isenabled(), sdk2_sha256=digest(BINARY), pid=os.getpid(),
                graph_checks=0, capture_complete=False, raw_packets=0)
    count = 0
    graph = GraphGuard(meta).check
    class Proxy:
        def __init__(self, name):
            self.node = original_create(name+'_readonly_'+str(os.getpid()),
                                        enable_rosout=False, start_parameter_services=False)
        def __getattr__(self, key):
            return getattr(self.node, key)
        def create_publisher(self, *args, **kwargs):
            raise RuntimeError('Recorder forbids publishing')
        def create_subscription(self, kind, topic, original, qos):
            require(kind is Odometry and topic == TOPIC, 'Unexpected subscription')
            def tap(msg):
                nonlocal count
                t = now()
                require(count < len(raw), 'Packet buffer full')
                ros_ns = self.node.get_clock().now().nanoseconds
                raw_linear = vec(msg.twist.twist.linear)
                original(msg)  # Unmodified production callback, once per received message.
                value = check.read_odom()
                require(value is not None, 'No data after callback')
                p, twist, stamp = msg.pose.pose, msg.twist.twist, msg.header.stamp
                row = raw[count]
                row['callback'],row['ros_ns'],row['header_ns'] = t,ros_ns,stamp.sec*10**9+stamp.nanosec
                row['frame'],row['child'] = msg.header.frame_id,msg.child_frame_id
                row['xyz'],row['xyzw'] = vec(p.position),(*vec(p.orientation),p.orientation.w)
                row['linear'],row['omega'] = raw_linear,vec(twist.angular)
                row['pose_cov'],row['twist_cov'] = msg.pose.covariance,msg.twist.covariance
                row['write_id'] = check.odom['write_count'][0]
                row['host_mono'],row['shm_header'] = value.host_mono,value.recv
                row['shm_child'],row['shm_linear'] = value.child_frame,value.linear
                row['done'] = now()
                count += 1
                require(msg.child_frame_id == CHILD and msg.header.frame_id == 'odom', 'Frame changed')
                require(np.isfinite(row['linear']).all(), 'Nonfinite twist')
            return self.node.create_subscription(kind, topic, tap, qos)
    def create(name):
        node = Proxy(name)
        try:
            time.sleep(2.0)
            require(not node.get_parameter('use_sim_time').value, 'Simulation clock')
            # Gather a baseline before the SDK receiver or sampling process exists.
            for i in range(5):
                if i:
                    time.sleep(.25)
                graph(node)
            print('PREEXISTING_LOWCMD_COUNT', meta['lowcmd_start'], 'LOCAL_LOWCMD_COUNT', 0, flush=True)
            return node
        except BaseException:
            node.destroy_node()
            raise
    def spin(proxy):
        node = proxy.node
        graph(node)
        stop, next_check = now()+85, now()
        proc = subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'sample',str(path)],
                                stdin=subprocess.DEVNULL)
        try:
            while proc.poll() is None:
                require(rclpy.ok() and now() < stop, 'Bridge timeout or ROS stopped')
                if now() >= next_check:
                    graph(node)
                    next_check = now()+.25
                rclpy.spin_once(node, timeout_sec=.020)
            graph(node)
            require(proc.returncode == 0, 'Sampler failed')
            meta['capture_complete'] = True
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    # Only the private diagnostic process observes subscription callbacks.
    with sh.SharedSensorsReader(path) as check:
        try:
            rclpy.create_node, rclpy.spin = create, spin
            sh.robot_bridge_main(path, lowstate_topic='', odom_topic=TOPIC, joystick_topic='',
                                 sdk2_interface=NIC, sdk2_binary=str(BINARY))
            require(meta['capture_complete'], 'Capture interrupted')
        finally:
            rclpy.create_node, rclpy.spin = original_create, original_spin
            if rclpy.ok():
                rclpy.shutdown()
            meta['raw_packets'] = count
            save('packets.npy', raw[:count])
            write('meta.json', meta)
            print('CAPTURE', {k:meta[k] for k in ('graph_checks','capture_complete',
                  'raw_packets','lowcmd_start','lowcmd_last','own_lowcmd_last') if k in meta}, flush=True)

def stats(data):
    return dict(zip(('min','median','p95','max'),np.percentile(data,[0,50,95,100]).tolist()))

def norm(v):
    return np.linalg.norm(v,axis=1)

def pose_check(raw):
    # Internal odometry consistency only. Reject invalid pose or discontinuous intervals.
    from scipy.spatial.transform import Rotation
    q, x, v = raw['xyzw'], raw['xyz'], raw['linear']
    dt = np.diff(raw['header_ns'])*1e-9
    ok = (abs(norm(q)-1)<.02) & np.isfinite(x).all(axis=1)
    valid = (dt>0) & (dt<=.06) & ok[:-1] & ok[1:]
    result = dict(invalid_pose=int((~ok).sum()), unusable_intervals=int((~valid).sum()))
    w = np.zeros_like(v)
    if ok.any():
        w[ok] = Rotation.from_quat(q[ok]).apply(v[ok])
    windows = []
    for a in range(0,len(dt)-24,25):
        b = a+25
        if valid[a:b].all():
            delta = x[b]-x[a]
            integ = (.5*(w[a:b]+w[a+1:b+1])*dt[a:b,None]).sum(axis=0)
            windows.append([dt[a:b].sum(),np.linalg.norm(delta),np.linalg.norm(integ),np.linalg.norm(delta-integ)])
    result['windows_25_intervals'] = len(windows)
    if windows:
        for k,arr in zip(('window_s','pose_delta_m','integrated_twist_m','difference_m'),np.array(windows).T):
            result[k] = stats(arr)
    return result

def analyze():
    # Run only after the real reader exits. Pack observations, never instantiate a model.
    from deploy.g1 import Q0, SDK_NAMES
    from deploy.observations import pack_states_np
    p=np.load(OUT/'packets.npy',allow_pickle=False)
    s=np.load(OUT/'samples.npy',allow_pickle=False)
    require(len(s)==N and len(p)>1,'Partial capture')
    host=p['host_mono']
    require(np.all(np.diff(host)>0),'Callback IDs not unique or out of order')
    idx=np.searchsorted(host,s['host_mono'])
    require(np.all(idx<len(host)) and np.array_equal(host[idx],s['host_mono']),'Unmatched callback ID')
    require(np.all(np.diff(idx)>=0),'Reverse sample order')
    r=s['robot']
    bridge=sh.SharedSamples(None,expected_machine=5)
    packed=np.empty((len(s),2,3),np.float32)
    for i in range(len(s)):
        slot=sh.RobotSlot(**{key:r[key][i] for key in sh.ROBOT_SLOT_DTYPE.names if key!='pad'})
        state=bridge._state(slot,s['linear'][i])
        a,b=pack_states_np(state.linear,state.angular,state.base.inv().apply([0,0,-1]),
                           state.q,state.dq,np.zeros(29),np.zeros(3),Q0,np.zeros_like(Q0))
        require(a.shape==(99,) and b.shape==(70,), 'Unexpected observation shape')
        packed[i]=a[:3],b[:3]
    ref=p['linear'][idx]
    v32=ref.astype(np.float32)
    hs=p['header_ns']
    expected_h=(hs//10**9).astype(float)+(hs%10**9)*1e-9
    raw_bad=np.any(p['linear']!=p['shm_linear'],axis=1)
    sample_bad=np.any(ref!=s['linear'],axis=1)
    shared_bad=np.any(p['shm_linear'][idx]!=s['linear'],axis=1)
    a_bad=np.any(v32!=packed[:,0],axis=1)
    b_bad=np.any(v32!=packed[:,1],axis=1)
    same=np.diff(idx)==0
    gap=np.maximum(np.diff(idx)-1,0)
    interval=np.diff(s['t'])
    age=s['t']-s['host_mono']
    lag=s['t']-r['recv']
    active=p[idx[0]:idx[-1]+1]
    header_diff=np.diff(active['header_ns'])
    offset=(active['ros_ns']-active['header_ns'])*1e-9
    speeds=norm(active['linear'])
    sample_speed=norm(ref)
    near=sample_speed<.01
    mismatches=dict(
        writer_sequence=int(np.sum(p['write_id']!=np.arange(1,len(p)+1))),
        raw_header_to_shm=int(np.sum(expected_h!=p['shm_header'])),
        raw_child_to_shm=int(np.sum(p['child']!=p['shm_child'])),
        raw_linear_to_shm=int(raw_bad.sum()), shm_header_to_reader=int(np.sum(s['shm_header']!=p['shm_header'][idx])),
        shm_child_to_reader=int(np.sum(s['child']!=p['shm_child'][idx])),
        raw_linear_to_reader=int(sample_bad.sum()), shm_linear_to_reader=int(shared_bad.sum()),
        reader_to_99_vs_raw_f32=int(a_bad.sum()),
        reader_to_70_vs_raw_f32=int(b_bad.sum()),
        reader_to_99_vs_reader_f32=int(np.any(s['linear'].astype('f4')!=packed[:,0],axis=1).sum()),
        reader_to_70_vs_reader_f32=int(np.any(s['linear'].astype('f4')!=packed[:,1],axis=1).sum()),
        crossed_0p01_after_f32=int(np.sum((norm(packed[:,0].astype(float))<.01)!=near)),
        unexpected_zero_after_f32=int(np.sum(np.any(ref!=0,axis=1)&~np.any(packed[:,0]!=0,axis=1))))
    timing=dict(
        sample_dt_ms=stats(interval*1e3), invalid_dt=int(((interval<.010)|(interval>.035)).sum()),
        callback_age_ms=stats(age*1e3), lowstate_age_ms=stats(lag*1e3),
        callback_age_invalid=int(((age<-.020)|(age>.060)).sum()),
        lowstate_age_invalid=int(((lag<-.020)|(lag>.020)).sum()),
        repeated_robot_seq=int(np.sum(np.diff(r['seq'])==0)),
        callback_dt_ms=stats(np.diff(active['callback'])*1e3),
        callback_work_ms=stats((active['done']-active['callback'])*1e3),
        header_dt_ms=stats(header_diff*1e-6), header_repeats=int(np.sum(header_diff==0)),
        header_reverse=int(np.sum(header_diff<0)),header_gaps_gt60ms=int(np.sum(header_diff>60000000)),
        local_ros_minus_header_s=stats(offset),offset_span_ms=float(np.ptp(offset)*1e3))
    d=dict(
        packets_total=len(p), packets_in_span=len(active), samples=len(s), paired=len(idx),
        distinct_sampled=int(len(np.unique(idx))), same_packet_again=int(same.sum()),
        intermediate_packets_not_selected=int(gap.sum()), mismatches=mismatches,
        raw_to_shm_max_abs=float(abs(p['linear']-p['shm_linear']).max()),
        raw_to_reader_max_abs=float(abs(ref-s['linear']).max()),
        f32_roundoff_max_abs=float(abs(ref-v32.astype(float)).max()),
        packed_99_max_abs_vs_f32=float(abs(packed[:,0]-v32).max()),
        packed_70_max_abs_vs_f32=float(abs(packed[:,1]-v32).max()),
        timing=timing, frame_pairs=np.unique(np.stack((active['frame'],active['child']),axis=1),axis=0).tolist(),
        raw_speed_m_s=stats(speeds),raw_nonzero=int(np.sum(speeds>0)),
        raw_near=int(np.sum(speeds<.01)), raw_other=int(np.sum(speeds>=.01)),
        raw_distinct_linear=int(len(np.unique(active['linear'],axis=0))),
        sample_near=int(near.sum()),sample_other=int((~near).sum()),
        raw_omega_nonfinite=int((~np.isfinite(active['omega']).all(axis=1)).sum()),
        velocity_mean_m_s=active['linear'].mean(axis=0).tolist(),
        velocity_std_m_s=active['linear'].std(axis=0).tolist(),
        raw_exactly_unchanged=int(np.all(np.diff(active['linear'],axis=0)==0,axis=1).sum()),
        raw_odom_hz=float((len(active)-1)/(active['callback'][-1]-active['callback'][0])),
        lowstate_hz=float((int(r['seq'][-1])-int(r['seq'][0]))/(r['recv'][-1]-r['recv'][0])) if r['recv'][-1]>r['recv'][0] else None,
        sampling_hz=float((len(s)-1)/(s['t'][-1]-s['t'][0])),
        max_dq_rad_s=float(abs(r['dq']).max()),max_gyro_rad_s=float(norm(r['gyro']).max()),
        max_joint_span_rad=float(np.ptp(r['q'],axis=0).max()),
        pose_vs_twist=pose_check(active))
    if not d['raw_omega_nonfinite']:
        d['raw_omega_norm_rad_s']=stats(norm(active['omega']))
    d['sdk_gyro_norm_rad_s']=stats(norm(r['gyro']))
    d['transport_equal']=all(v==0 for k,v in mismatches.items() if k!='crossed_0p01_after_f32')
    d['cadence_ok']=not any(timing[k] for k in ('invalid_dt','callback_age_invalid','lowstate_age_invalid','repeated_robot_seq'))
    d['header_order_ok']=not (timing['header_repeats'] or timing['header_reverse'])
    d['scope']='official_controller_passive_recording'
    d['first_bad_packet_indices']=np.flatnonzero(raw_bad)[:10].tolist()
    d['first_bad_sample_indices']=np.flatnonzero(sample_bad|shared_bad|a_bad|b_bad)[:10].tolist()
    with (OUT/'pairs.npz').open('xb') as f:
        np.savez(f,packet_index=idx,packed99_linear=packed[:,0],packed70_linear=packed[:,1],sdk_names=SDK_NAMES)
    write('result.json',d)
    print(json.dumps(d,indent=2,allow_nan=False))
    require(d['transport_equal'] and d['cadence_ok'] and d['header_order_ok'], 'Check discrepancies in result.json')
    print('DYNAMIC_READONLY_CHECKS_COMPLETE')

def run():
    require(os.getenv('ORIN_CAPTURE_011') == 'once', 'Use audited launch wrapper')
    require(digest(BINARY)=='8bd490218e70e7a7aebec91dc9e181d8348f4659a1f34e0d5cbbcad802d79939','Unexpected SDK2 receiver')
    require(gc.isenabled(), 'Default GC required')
    require(all(not (OUT/name).exists() for name in ('samples.npy','packets.npy','meta.json','result.json','pairs.npz')), 'Use a new private output directory')
    require(BINARY.is_file() and os.access(BINARY,os.X_OK) and BINARY.resolve().name=='stepjepa_state',
            'Expected the existing read-only stepjepa_state receiver')
    for mod in (sh,sdk2_state):
        require(Path(mod.__file__).resolve().parent==ROOT/'deploy','Wrong deployment module')
    with tempfile.TemporaryDirectory(prefix='g1-odom-audit-',dir='/dev/shm') as tmp:
        path=Path(tmp)/'sensor.bin'
        with path.open('xb') as stream:
            stream.truncate(sh.SHM_SIZE)
        capture(path)
    print('CAPTURE_FINISHED_RECEIVERS_EXITED',flush=True)
    analyze()

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='sample':
        sample(Path(sys.argv[2]))
    elif len(sys.argv)==1:
        run()
    else:
        raise SystemExit('Unexpected arguments')
