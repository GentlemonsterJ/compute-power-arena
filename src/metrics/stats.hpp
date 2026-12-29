#pragma once
#include <iostream>
struct Stats {
    long won=0,ontime=0,late_dead=0,multiple=0,zero=0,retries=0;
    double revenue=0,penalties=0,slowdown=0,used=0,busy=0,window_busy=0,wait=0,estimate_penalty=0;
    void record(const Order& q,double start,double end,double payment,int count,int round,
                double predicted_cost,double window,const Clock& c){
        ++won; ontime+=end<=q.due; late_dead+=end>q.deadline; multiple+=count>1;
        zero+=payment==0; retries+=round>0;
        revenue+=payment; penalties+=q.penalty(end); estimate_penalty+=predicted_cost;
        slowdown+=(end-q.arrival)/(end-start);
        wait+=start-q.arrival;
        used+=q.gpu*(c.energy(end)-c.energy(start));
        busy+=q.gpu*(end-start);
        window_busy+=q.gpu*std::max(0.,std::min(window,end)-start);
    }
    void print(std::ostream& f)const {
        f<<won<<','<<ontime<<','<<late_dead<<','<<multiple<<','<<zero<<','<<retries<<','
         <<revenue<<','<<penalties<<','<<slowdown<<','<<used<<','<<busy<<','<<window_busy<<','<<wait<<','<<estimate_penalty;
    }
};
