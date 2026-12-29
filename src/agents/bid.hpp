#pragma once
#include <cmath>
#include <algorithm>
#include <limits>
struct Order {
    int sku, gpu, cpu;
    double arrival, forecast, due, deadline, low, high, fine, fine_max, fine_dead;
    double price(double t) const {
        return t>=due ? high : low+(high-low)*(t-arrival)/(due-arrival);
    }
    double penalty(double finish) const {
        if(finish<=due) return 0;
        if(finish>deadline || deadline==due) return fine_dead;
        return fine+(fine_max-fine)*(finish-due)/(deadline-due);
    }
};

constexpr double INF=std::numeric_limits<double>::infinity();
inline double bid(double price,double penalty,bool aggressive,bool coop){
    double gain=price-penalty;
    if(gain<=0) return INF;
    return coop || aggressive ? price-gain : price;
}
