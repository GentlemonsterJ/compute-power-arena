#include "../scheduler/pool.hpp"
#include "../auction/reverse.hpp"
#include "../metrics/stats.hpp"
#include "../agents/policy.hpp"
#include "ledger.hpp"
#include "../agents/ewa.hpp"
#include <optional>
#include <fstream>
#include <iomanip>
#include <string>
using namespace std;

struct Event {
    double time;
    int kind; // 0 physical completion, 1 auction
    double neg_price;
    int id,dc,round;
    bool operator>(const Event& b)const{
        return tie(time,kind,neg_price,id)>tie(b.time,b.kind,b.neg_price,b.id);
    }
};
struct Agent {
    Clock clock;
    vector<Pool> pools;
    Stats stats;
};
struct Market {
    Agent centers[4];
    vector<Order> orders;
    vector<double> duration; // environment only
    vector<double> paid,predicted;
    vector<int> num,round;
    priority_queue<Event,vector<Event>,greater<Event>> agenda;
    ofstream log;
    int retry,grid;
    uint64_t seed;
    string policy;
    bool coop;
    double window=0;
    double cutoff=INF;
    optional<QuotePolicy> method;
    optional<ewa::Adapter> learning;
    vector<OrderRecord> ledger;

    void offer(int id,double t,int attempt){
        if(t<=orders[id].due)
            agenda.push({t,1,-orders[id].price(t),id,-1,attempt});
    }
    void dispatch(int dc,int sku,double t){
        auto &agent=centers[dc];
        auto &pool=agent.pools[sku];
        while(!pool.waiting.empty()){
            int id=pool.waiting.front();
            const Order& j=orders[id];
            if(!pool.fits(j)) break;
            pool.waiting.pop_front();
            pool.start(id,j,t);
            double end=agent.clock.finish(t,duration[id]);
            assert(end>t);
            agenda.push({end,0,0,id,dc,0});
            if(method) {
                ledger[id].start=t;
                continue;
            }
            agent.stats.record(j,t,end,paid[id],num[id],round[id],predicted[id],window,agent.clock);
            if(log.is_open()){
                log<<"run,"<<id<<','<<t<<','<<dc<<','<<end<<','<<paid[id]<<','<<j.penalty(end)
                   <<','<<j.gpu<<','<<pool.free_gpu<<','<<pool.free_cpu<<"\n";
            }
        }
    }
    void trade(Event e){
        const Order& j=orders[e.id];
        double price=-e.neg_price;
        array<double,4> quotes,costs;
        const uint64_t key=seed*0x9e3779b97f4a7c15ULL+
                          uint64_t(e.id)*0xbf58476d1ce4e5b9ULL+uint64_t(e.round);
        for(int i=0;i<4;++i){
            double finish=centers[i].pools[j.sku].predict(e.time,j,orders);
            costs[i]=j.penalty(finish);
            quotes[i]=learning?learning->quote(i,e.id,e.round,e.time,price,costs[i],key):
                      method?method->quote(i,j,e.time,costs[i]):bid(price,costs[i],!coop && policy[i]=='1',coop);
        }
        auto sale=auction(quotes,price,coop,key);
        if(learning)learning->close_round(quotes,sale,key);
        if(method) ledger[e.id].offer(e.time,price,quotes,sale);
        if(log.is_open()){
            log<<"bid,"<<e.id<<','<<e.time<<','<<sale.winner<<','<<price<<','<<sale.payment;
            for(double q:quotes) log<<','<<q;
            log<<"\n";
        }
        if(sale.winner<0){
            // At most one retry per hour, plus a final due-time attempt on the event clock.
            if(e.time<j.due) offer(e.id,grid?e.time+grid:min(j.due,e.time+retry),e.round+1);
            return;
        }
        paid[e.id]=sale.payment; predicted[e.id]=costs[sale.winner];
        num[e.id]=sale.count; round[e.id]=e.round;
        centers[sale.winner].pools[j.sku].enqueue(e.id);
        dispatch(sale.winner,j.sku,e.time);
    }
    void run(istream& in,istream& env,ostream& result,string path){
        if(path!="-" && !method){log.open(path);log<<setprecision(16);}
        int types,hours,cpu;
        double idle,dynamic;
        coop=!method && policy=="coop";
        env>>grid>>retry>>cpu>>idle>>dynamic>>types>>hours;
        for(auto& a:centers){
            a.clock.grid=grid; a.pools.resize(types);
            double speed,watts;
            env>>speed;
            for(auto& pool:a.pools){int slots; env>>slots;pool.init(slots,cpu,&a.clock);}
            for(int i=0;i<hours;i++){env>>watts; a.clock.hour(watts,idle,dynamic,speed);}
        }
        if(!env || !in) throw runtime_error("bad environment");
        Order j; double actual;
        while(in>>j.sku>>j.gpu>>j.cpu>>j.arrival>>j.forecast>>j.due>>j.deadline
              >>j.low>>j.high>>j.fine>>j.fine_max>>j.fine_dead>>actual){
            assert(j.gpu>0 && j.forecast>0 && j.arrival>=window && actual>0 && j.sku<types);
            window=j.arrival; orders.push_back(j); duration.push_back(actual);
            offer(int(orders.size())-1,tick(j.arrival,grid),0);
        }
        if(orders.empty() || !in.eof()) throw runtime_error("bad jobs");
        window+=3600;
        size_t n=orders.size();
        if(method){
            if(!(cutoff>0 && std::isfinite(cutoff))) throw invalid_argument("invalid horizon");
            for(const auto& order:orders)
                if(!(order.arrival<cutoff && order.deadline<cutoff))
                    throw invalid_argument("fixed horizon must include all contract deadlines");
            ledger.resize(n);
        }
        paid.resize(n); predicted.resize(n); num.resize(n); round.resize(n);
        double last=window;
        while(!agenda.empty()){
            auto e=agenda.top();agenda.pop();
            if(e.time>cutoff || (learning && learning->pilot_stop>0 && e.time>=learning->pilot_stop)) break;
            last=max(last,e.time);
            if(e.kind==1){trade(e);continue;}
            if(method) ledger[e.id].finish=e.time;
            auto& q=orders[e.id];
            if(learning)learning->resolve(e.id,e.time,q.penalty(e.time));
            centers[e.dc].pools[q.sku].release(e.id,q);
            dispatch(e.dc,q.sku,e.time);
        }
        if(method){
            if(learning){
                learning->finish(cutoff,orders);
                if(learning->pilot_stop>0)return;
            }
            ofstream out(path);
            out.exceptions(ios::badbit | ios::failbit);
            out<<setprecision(17);
            out<<"row_id,attempts,last_bid_s,market_price,bid_dc0,bid_dc1,bid_dc2,bid_dc3,"
                 "winner,revenue,penalty,start_s,finish_s,gpu_seconds,status\n";
            for(size_t id=0;id<n;++id) ledger[id].write(out,id,orders[id],cutoff);
            out.close();
            return;
        }
        result<<setprecision(16);
        int i=0;
        for(auto& a:centers){
            for(auto& pool:a.pools) assert(pool.waiting.empty() && pool.running.empty() && pool.slots==pool.free_gpu);
            result<<i++<<','<<n<<','<<window<<','<<last<<',';
            a.stats.print(result);result<<"\n";
        }
    }
};
int main(int argc,char** argv){
    if(argc!=6 && !((argc==8 || (argc==10 && string(argv[3])=="ewa")) && string(argv[6])=="--ledger")){
        cerr<<"usage: market jobs environment policy seed output [--ledger horizon_s [ewa_spec feedback_file]]\n";
        return 1;
    }
    ifstream jobs(argv[1]),env(argv[2]);
    if(!jobs || !env) return 2;
    Market m;
    m.seed=stoull(argv[4]); m.policy=argv[3];
    if(argc>=8){
        if(argc==10)m.learning.emplace(argv[8],argv[9]);
        m.method.emplace(argc==10?"0000":m.policy);
        m.cutoff=stod(argv[7]);
    }
    m.run(jobs,env,cout,argv[5]);
}
