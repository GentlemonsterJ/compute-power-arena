#pragma once
#include "bid.hpp"
#include <string>
#include <stdexcept>

// Only bidding belongs here. Settlement, the event clock and trace durations
// stay in the environment. A fresh policy is created for each independent run.
struct QuotePolicy {
    std::string key;
    explicit QuotePolicy(const std::string& method): key(method) {
        if (key!="coop_bid" && (key.size()!=4 || key.find_first_not_of("01")!=std::string::npos))
            throw std::invalid_argument("unknown bid policy: "+key);
    }
    double quote(int dc,const Order& order,double now,double predicted_penalty) const {
        const bool cooperative_bid=key=="coop_bid";
        return bid(order.price(now),predicted_penalty,!cooperative_bid && key[dc]=='1',cooperative_bid);
    }
};
