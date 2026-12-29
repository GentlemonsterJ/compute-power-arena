#pragma once
#include "../agents/bid.hpp"
#include "../auction/reverse.hpp"
#include <iomanip>
#include <ostream>
#include <stdexcept>
#include <vector>

// One record per arrival. Retries update the offer, never the settlement.
struct OrderRecord {
    int attempts=0;
    double last_bid=-1,start=-1,finish=-1,price=0;
    std::array<double,4> bids{INF,INF,INF,INF};
    Sale sale;
    void offer(double time,double market,const std::array<double,4>& quotes,Sale result){
        if(sale.winner>=0) throw std::logic_error("duplicate award");
        ++attempts;
        last_bid=time;
        price=market;
        bids=quotes;
        sale=result;
    }
    void write(std::ostream& out,int id,const Order& j,double horizon)const{
        const bool won=sale.winner>=0, done=finish>=0;
        if(done && (!won || start<0 || finish>horizon)) throw std::logic_error("invalid finish");
        const char* status=!won?"unawarded":!done?"unfinished":finish<=j.due?"on_time":"late";
        // Upstream credits payment at award. A contract still open past
        // its hard deadline incurs only the terminal penalty.
        const double fine=!won?0:done?j.penalty(finish):j.fine_dead;
        const double busy=start<0?0:j.gpu*((done?finish:horizon)-start);
        out<<id<<','<<attempts<<','<<last_bid<<','<<price;
        for(double quote:bids) {
            out<<',';
            if(std::isfinite(quote)) out<<quote;
        }
        out<<','<<sale.winner<<','<<sale.payment<<','<<fine<<',';
        if(start>=0) out<<start;
        out<<',';
        if(done) out<<finish;
        out<<','<<busy<<','<<status<<'\n';
    }
};
