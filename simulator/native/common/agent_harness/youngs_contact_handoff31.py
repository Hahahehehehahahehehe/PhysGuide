"""One reviewed native contact-parameter transition, never physical state transfer.

The exact published phase-native backend gets one explicit parameter API for
a single500um-to25um frame-boundary handoff. Its existing native time-step,
numerics and warm-search objects are retained. It does
not replace the backend, create/recover a world, or touch a robot/gel state.
"""
CPP=r'''
#include <contact_system/global_contact_manager.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <iomanip>
#include <string>
#include <algorithm>
namespace {
std::atomic<uipc::Float*> activation{nullptr};
std::atomic<uipc::Json*> scene_configuration{nullptr};
std::atomic<std::uint64_t> calls{0},changes{0};
std::atomic<bool> multiple{false};
double observed=0.,post_min=0.,post_max=0.;std::uint64_t post_calls=0;
}
// SLOT_API_EXPORTS
extern "C" __attribute__((visibility("default"))) int univtac_contact31_read(double* value,std::uint64_t* count,std::uint64_t* transitions) {
    *count=calls.load();*transitions=changes.load();auto* p=activation.load();
    if(multiple.load())return -2;if(!p)return -1;*value=static_cast<double>(*p);return 0;
}
extern "C" __attribute__((visibility("default"))) int univtac_contact31_handoff() {
    auto* p=activation.load();if(multiple.load())return -2;if(!p)return -1;
    if(changes.load()!=0)return -3;
    if(!std::isfinite(*p) || std::abs(static_cast<double>(*p)-0.0005)>1e-12)return -4;
    auto* config=scene_configuration.load();if(!config)return -5;
    try { if(std::abs((*config)["contact"]["d_hat"].get<double>()-0.0005)>1e-12)return -6;(*config)["contact"]["d_hat"]=0.000025; }
    catch(...){return -7;}
    *p=static_cast<uipc::Float>(0.000025);changes.fetch_add(1);return 0;
}
extern "C" __attribute__((visibility("default"))) const char* univtac_contact31_audit_json() {
    static thread_local std::string result;std::ostringstream out;out<<std::setprecision(17);
    out<<"{\"last_observed_d_hat_m\":"<<observed<<",\"post_observer_calls\":"<<post_calls;
    if(post_calls)out<<",\"post_min_d_hat_m\":"<<post_min<<",\"post_max_d_hat_m\":"<<post_max;
    out<<"}";result=out.str();return result.c_str();
}
'''


def patch_phase_source(raw,expected_sha):
    import hashlib
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Actual released phase contact source changed')
    source=raw.decode();assignment='    m_impl.d_hat        = info["contact"]["d_hat"].get<Float>();'
    observer='joint8_phase::observe("global_contact_manager",m_impl.dt);'
    if source.count(assignment)!=1 or source.count(observer)!=1:raise ValueError('Published phase contact registration changed')
    registration='''
    auto* pointer=&m_impl.d_hat;auto* expected=static_cast<uipc::Float*>(nullptr);
    if(!activation.compare_exchange_strong(expected,pointer) && expected!=pointer)multiple.store(true);
    scene_configuration.store(const_cast<uipc::Json*>(&info));
'''
    audit='''
        observed=m_impl.d_hat;calls.fetch_add(1);
        if(changes.load()) { if(!post_calls){post_min=post_max=observed;}else{post_min=std::min(post_min,observed);post_max=std::max(post_max,observed);}++post_calls; }
'''
    preamble,api=CPP.split('// SLOT_API_EXPORTS')
    return preamble+'\n'+source.replace(assignment,assignment+registration).replace(observer,observer+audit)+'\n'+api


def native_port(contract):
    import ctypes,hashlib
    from pathlib import Path
    artifact=contract['native_contact_handoff_artifact']
    base=Path('/published-phase-native/bin/libuipc_backend_cuda.so')
    if hashlib.sha256(base.read_bytes()).hexdigest()!=artifact['native_backend_sha256']:raise RuntimeError('Published phase contact backend ABI changed')
    if hashlib.sha256(CPP.encode()).hexdigest()!=artifact['CPP_sha256']:raise RuntimeError('Native contact extension code changed')
    path=Path('/phase-native/bin/libuipc_backend_cuda.so')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=artifact['sha256']:raise RuntimeError('Native contact handoff artifact changed')
    lib=ctypes.CDLL(str(path),mode=ctypes.RTLD_GLOBAL)
    lib.univtac_contact31_read.argtypes=[ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_uint64),ctypes.POINTER(ctypes.c_uint64)]
    lib.univtac_contact31_read.restype=ctypes.c_int
    lib.univtac_contact31_handoff.argtypes=[];lib.univtac_contact31_handoff.restype=ctypes.c_int
    lib.univtac_contact31_audit_json.restype=ctypes.c_char_p
    def read():
        distance=ctypes.c_double();count=ctypes.c_uint64();changes=ctypes.c_uint64()
        status=lib.univtac_contact31_read(ctypes.byref(distance),ctypes.byref(count),ctypes.byref(changes))
        if status!=0:raise RuntimeError('Registered native contact hook is not active or scene is ambiguous: '+str(status))
        import json
        return dict(effective_d_hat_m=distance.value,native_hook_calls=count.value,transitions=changes.value,**json.loads(lib.univtac_contact31_audit_json().decode()))
    return lib,read


def handoff(task,contract,directory):
    import json,math
    from pathlib import Path
    if contract.get('continuous_contact_handoff')!='checkpoint709d-500um-to-main25um-v1':raise RuntimeError('Unregistered contact handoff')
    if getattr(task,'_multirate_pending',0)!=0:raise RuntimeError('Contact handoff needs a completed native solve, not a half interval')
    lib,read=native_port(contract);initial=read()
    if initial['transitions']!=0 or not math.isclose(initial['effective_d_hat_m'],.0005,rel_tol=0,abs_tol=1e-12):raise RuntimeError('Acquisition contact state changed before sealing')
    # This is the source's read-only digest of current geometry, velocities,
    # native robot/reference, pending reactions and stable object identities.
    initial_config=float(task.uipc_sim.sio.to_json()['__data__']['config']['contact']['d_hat'])
    before=task.continuity_snapshot();before['world_identity']=id(task.uipc_sim.world);before['engine_identity']=id(task.uipc_sim.engine)
    result=lib.univtac_contact31_handoff()
    if result!=0:raise RuntimeError('Native contact handoff refused: '+str(result))
    actual=read();after=task.continuity_snapshot();after['world_identity']=id(task.uipc_sim.world);after['engine_identity']=id(task.uipc_sim.engine)
    proof=dict(protocol=contract['continuous_contact_handoff'],initial=initial,actual=actual,
        before=before,after=after,all_state_and_identities_unchanged=before==after,
        physics_steps_advanced=0,world_created_or_recovered=False,physical_state_written=False,
        native_parameter_only=True,artifact=contract['native_contact_handoff_artifact'],
        scene_config_before_d_hat_m=initial_config,
        scene_config_after_d_hat_m=float(task.uipc_sim.sio.to_json()['__data__']['config']['contact']['d_hat']))
    valid=before==after and actual['native_hook_calls']==initial['native_hook_calls'] and actual['transitions']==1 and math.isclose(actual['effective_d_hat_m'],.000025,rel_tol=0,abs_tol=1e-12) and math.isclose(proof['scene_config_after_d_hat_m'],.000025,rel_tol=0,abs_tol=1e-12)
    proof['passed']=valid;(Path(directory)/'live-contact-handoff.json').write_text(json.dumps(proof,indent=2))
    if not valid:raise RuntimeError('Native contact handoff failed state continuity or effective parameter check')
    # Keep the Python registration consistent with the now-effective native
    # scalar. The immutable Scene initialization JSON is disclosed separately.
    task.cfg.uipc_sim.contact.d_hat=.000025;task.uipc_sim.cfg.contact.d_hat=.000025
    return proof
