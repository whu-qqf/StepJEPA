// No transport client. Two modes: virtual clock fixture and deterministic Drive replay.
#include "trace_drive.hpp"
#include <cstdio>
#include <chrono>
#include <vector>
using namespace sj;
template<class T> T decode(const Event& e) {
    T x{};
    require(e.size==sizeof(x),"payload size");
    std::memcpy(&x,e.data,sizeof(x));
    return x;
}
void replay(Drive& d) {
    Event e{};
    bool stopped=false, exited=false;
    std::string expected;
    while (std::cin.read(reinterpret_cast<char*>(&e),sizeof(e))) {
        try {
            require(e.size<=sizeof(e.data),"oversize event");
            const auto t=e.stamp;
            if (e.kind==FAULT) {
                if (!expected.empty()) require(expected==std::string(e.data,e.size),"exception");
                expected.clear();
                stopped=true;
            } else if (e.kind==EXIT) exited=true;
            else {
                require(expected.empty() && !stopped,"event after fault");
                try {
                    switch(e.kind) {
                    case LOW: d.state(t,decode<State>(e)); break;
                    case PAD: d.remote(t,decode<Pad>(e)); break;
                    case OWNER: {
                        auto x=decode<std::array<int,2>>(e);
                        d.owner(t,x[0],x[1]?"active":""); break;
                    }
                    case REQUEST: {
                        auto req=d.request(t);
                        if (req!=std::string(e.data,e.size)) throw std::logic_error("request axes");
                        break;
                    }
                    case RESPONSE: d.reply(t,std::string(e.data,e.size)); break;
                    case IDLE: case WRITE_OK: case WRITE_FAILED: {
                        DriveSample actual{};
                        auto result=d.tick(t,&actual);
                        if (bool(result)!=(e.kind!=IDLE)) throw std::logic_error("presence");
                        if (result) {
                            auto stored=decode<DriveSample>(e);
                            actual.sent_ns=stored.sent_ns;
                            if (std::memcmp(&actual,&stored,sizeof(actual))) throw std::logic_error("drive sample");
                        }
                        break;
                    }
                    case CYCLE: case STATUS: case TRIGGER: case RECEIVE: case DISPATCH: break;
                    default: throw std::logic_error("kind");
                    }
                } catch (const std::runtime_error& err) {
                    if (e.kind!=LOW && e.kind!=RESPONSE && e.kind!=PAD && e.kind!=OWNER) throw;
                    expected=err.what();
                }
            }
            if (e.kind!=LOW && e.kind!=PAD && e.kind!=RESPONSE && e.kind!=OWNER)
                require(d.phase()==e.phase && d.latched()==bool(e.zero) && d.sequence()==e.seq,
                        "phase/seq/latch mismatch");
        } catch (const std::exception& err) {
            std::cerr<<"id="<<e.id<<" seq="<<e.seq<<" field="<<err.what()<<'\n';
            throw;
        }
    }
    require(!std::cin.gcount() && expected.empty() && exited,"missing terminal event");
}

void fixture(const Profile& p,Drive& d) {
    Audit a(d);
    Tap rx("receiver");
    State s{};
    s.mode_machine(p.machine);
    s.imu_state().quaternion()[0]=1;
    for (int j=0;j<29;++j) s.motor_state()[j].q(p.joints[j].nominal);
    Pad pad{};
    std::string line;
    std::vector<float> axes;
    std::getline(std::cin,line);
    std::istringstream in(line);
    float x;
    while (in>>x) axes.push_back(x);
    require(axes.size()==207,"expected 207 commands");
    int delivery=-1;
    std::string answer;
    std::vector<int64_t> cost;
    uint64_t digest=0, writes=0;
    int64_t t=0;
    for (int i=0;i<71000;++i) {
        auto start=clock_ns();
        t=1000*ms+i*2*ms;
        a.emit(CYCLE,t);
        if (i%50==0) a.owner(t,0,"");
        auto feedback=[&](int64_t time){
            s.tick(s.tick()+1);
            s.crc(crc(s));
            rx.put(LOW,time,s.tick(),0,false,&s,sizeof(s));
            a.state(time,s);
        };
        // A trigger followed by a different feedback tick before the next write.
        if (i==70583) {
            s.motor_state()[3].dq(-10.206f);
            feedback(t-ms);
            s.motor_state()[3].dq(0);
        }
        if (i==70999) s.imu_state().gyroscope()[1]=p.gyro+1;
        try {feedback(t);} catch(const std::exception& e) {
            require(i==70999 && std::string(e.what())=="gyro","unexpected fault");
            a.text(FAULT,t,e.what()); a.text(EXIT,t,"failure"); break;
        }
        if (i==70587) {
            // A duplicate callback must not renew the accepted write feedback.
            rx.put(LOW,t+1,s.tick(),1,false,&s,sizeof(s));
            a.state(t+1,s);
        }
        auto keys=[&](unsigned k){pad.keys(k);a.pad(t,pad);};
        if (i==9) {keys(0);keys(L1);keys(L1|A);keys(0);}
        if (i==34009) {keys(L1);keys(L1|X);}
        if (i==34018) keys(0);
        int64_t ipc=0;
        if (delivery==i) {a.emit(RECEIVE,t);a.reply(t,answer);}
        if (i%10==0) {
            const int seq=i/10+1;
            if (seq>=6853) {
                pad.ly(seq<7060?axes[seq-6853]:0);
                keys(0);
            }
            auto req=a.request(t);
            a.emit(DISPATCH,t);
            auto before=clock_ns();
            std::cout<<req<<" "<<t<<" "<<s.tick()<<std::endl;
            require(bool(std::getline(std::cin,answer)),"missing reply");
            ipc=clock_ns()-before;
            delivery=i+(seq==7000 ? 9 : 7);
        }
        DriveSample row{};
        if (auto cmd=d.tick(t,&row)) {
            row.sent_ns=t;
            a.emit(WRITE_OK,t,&row,sizeof(row));
            digest=digest*31+cmd->crc()+row.zero_latched;
            ++writes;
        } else a.emit(IDLE,t);
        cost.push_back(clock_ns()-start-ipc);
    }
    std::sort(cost.begin(),cost.end());
    std::cout<<"DONE "<<writes<<" "<<digest;
    for (double q:{.5,.95,.99,1.}) std::cout<<" "<<cost[size_t((cost.size()-1)*q)];
    std::cout<<" "<<(cost.end()-std::upper_bound(cost.begin(),cost.end(),2*ms))<<std::endl;
}
int main(int argc,char** argv) try {
    std::string line;
    require(argc==2 && bool(std::getline(std::cin,line)),"missing mode/profile");
    auto p=Profile::parse(line);
    Drive d(p);
    if (std::string(argv[1])=="fixture") fixture(p,d);
    else if (std::string(argv[1])=="replay") replay(d);
    else throw std::runtime_error("invalid mode");
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
