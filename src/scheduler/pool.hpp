#pragma once
#include "../agents/bid.hpp"
#include <vector>
#include <queue>
#include <deque>
#include <cassert>
#include <stdexcept>
#include <tuple>

inline double tick(double t,int grid){
    return grid ? std::ceil(t/grid)*grid : t;
}

// Hourly renewable power budget per installed card. Prefix integrals map
// wall time to equivalent seconds of work at the reference device speed.
struct Clock {
    std::vector<double> work{0},wh{0};
    int grid=0;
    void hour(double watts,double idle,double dynamic,double speed){
        double fraction=(watts-idle)/dynamic;
        if(fraction<=0 || fraction>1.000001) throw std::invalid_argument("energy profile");
        work.push_back(work.back()+3600*speed*fraction);
        wh.push_back(wh.back()+watts);
    }
    double at(const std::vector<double>& v,double t) const {
        int i=int(t/3600);
        if(i<0 || size_t(i+1)>=v.size()) throw std::out_of_range("extend supply horizon");
        return v[i]+(v[i+1]-v[i])*(t-i*3600)/3600;
    }
    double finish(double t,double duration) const {
        double target=at(work,t)+duration;
        auto pos=std::lower_bound(work.begin()+1,work.end(),target);
        if(pos==work.end()) throw std::out_of_range("extend supply horizon");
        int i=int(pos-work.begin())-1;
        double end=3600*(i+(target-work[i])/(work[i+1]-work[i]));
        return tick(end,grid);
    }
    double energy(double t) const {return at(wh,t);}
};

struct Release {
    double end; int id;
    bool operator>(const Release& r)const{return std::tie(end,id)>std::tie(r.end,r.id);}
};

struct Pool {
    int slots=0,cores=0,free_gpu=0,free_cpu=0;
    const Clock* clock=nullptr;
    std::vector<Release> running;
    std::deque<int> waiting;
    using Heap=std::priority_queue<Release,std::vector<Release>,std::greater<Release>>;
    Heap plan;
    int pg=0,pc=0;
    double cached=-1,tail=0;

    void init(int n,int cpu,const Clock* c){
        slots=free_gpu=n; cores=free_cpu=n*cpu; clock=c;
    }
    void release(int j,const Order& job){
        auto i=std::find_if(running.begin(),running.end(),[j](auto x){return x.id==j;});
        assert(i!=running.end());
        *i=running.back(); running.pop_back();
        free_gpu+=job.gpu; free_cpu+=job.cpu;
        assert(free_gpu<=slots && free_cpu<=cores);
        cached=-1;
    }
    bool fits(const Order& j)const{return free_gpu>=j.gpu && free_cpu>=j.cpu;}
    void start(int id,const Order& job,double t){
        assert(fits(job));
        free_gpu-=job.gpu; free_cpu-=job.cpu;
        running.push_back({clock->finish(t,job.forecast),id});
        cached=-1;
    }
    // Simulate FCFS packings using advertised estimates only. An overdue
    // running order receives a fresh estimate if still observed in service.
    void rebuild(double t,const std::vector<Order>& orders){
        cached=tail=t;
        pg=free_gpu; pc=free_cpu; plan=Heap{};
        for(auto r:running){
            if(r.end<=t) r.end=clock->finish(t,orders[r.id].forecast);
            plan.push(r);
        }
        for(int id:waiting){
            auto& q=orders[id];
            while(pg<q.gpu || pc<q.cpu){
                auto p=plan.top(); plan.pop(); tail=p.end;
                pg+=orders[p.id].gpu; pc+=orders[p.id].cpu;
            }
            pg-=q.gpu; pc-=q.cpu;
            plan.push({clock->finish(tail,q.forecast),id});
        }
    }
    double predict(double t,const Order& q,const std::vector<Order>& orders){
        if(q.gpu>slots || q.cpu>cores) return INF;
        if(waiting.empty() && fits(q)) return clock->finish(t,q.forecast);
        if(cached!=t) rebuild(t,orders);
        if(tail>=q.deadline) return INF;
        int gpu=pg,cpu=pc;
        double start=tail;
        std::vector<Release> restore;
        while(gpu<q.gpu || cpu<q.cpu){
            assert(!plan.empty());
            auto r=plan.top(); plan.pop(); restore.push_back(r);
            gpu+=orders[r.id].gpu; cpu+=orders[r.id].cpu;
            start=r.end;
        }
        for(auto r:restore) plan.push(r);
        return clock->finish(start,q.forecast);
    }
    void enqueue(int j){waiting.push_back(j); cached=-1;}
};
