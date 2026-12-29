#pragma once
#include "../agents/bid.hpp"
#include <array>
#include <cstdint>
#include <random>

struct Sale {int winner=-1, count=0; double payment=0;};
inline Sale auction(const std::array<double,4>& quotes,double price,bool coop,uint64_t key){
    Sale sale;
    double best=INF,second=INF;
    int tied[4],n=0;
    for(int i=0;i<4;i++){
        double q=quotes[i];
        if(!std::isfinite(q)) continue;
        sale.count++;
        if(q<best){second=best;best=q;n=0;}
        else second=std::min(second,q);
        if(q==best) tied[n++]=i;
    }
    if(!n) return sale;
    // Keyed by order and auction round, independent of the number of earlier ties.
    std::minstd_rand rng(key^(key>>32));
    rng.discard(4);
    sale.winner=tied[std::uniform_int_distribution<int>(0,n-1)(rng)];
    sale.payment=coop || sale.count==1 ? price : second;
    return sale;
}
