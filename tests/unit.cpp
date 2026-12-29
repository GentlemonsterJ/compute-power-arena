#include "../src/auction/reverse.hpp"
#include "../src/scheduler/pool.hpp"
#include <iostream>
using namespace std;
int main(){
    auto a=auction({9,3,4,INF},10,false,42);
    assert(a.winner==1 && a.payment==4 && a.count==3);
    assert(auction({0,0,5,8},10,false,21).payment==0);
    assert(auction({5,1,7,2},10,true,11).payment==10);
    auto only=auction({INF,INF,0,INF},10,false,0);
    assert(only.winner==2 && only.payment==10);
    assert(auction({INF,INF,INF,INF},10,false,1).winner==-1);
    int first=0;
    for(int k=1;k<=10000;k++){
        auto b=auction({2,8,2,INF},10,false,k);
        assert(b.winner==0||b.winner==2);
        assert(auction({2,8,2,INF},10,false,k).winner==b.winner);
        first+=b.winner==0;
    }
    assert(first>4700 && first<5300);
    assert(bid(10,2,false,false)==10 && bid(10,2,true,false)==2);
    assert(bid(10,2,false,true)==2 && bid(3,3,true,false)==INF && bid(3,4,false,false)==INF);
    Order j{0,2,2,0,100,200,300,10,20,2,6,30};
    assert(j.penalty(200)==0 && j.penalty(250)==4 && j.penalty(300)==6 && j.penalty(301)==30);
    assert(j.price(100)==15 && j.price(200)==20);
    Clock clock;
    clock.hour(160,20,140,1); clock.hour(90,20,140,1); clock.hour(160,20,140,1);
    assert(clock.finish(3500,200)==3800 && clock.energy(7200)==250);
    Pool p; p.init(3,2,&clock);
    vector<Order> jobs{j,j};
    p.start(0,j,0);
    assert(p.free_gpu==1 && !p.fits(j));
    assert(p.predict(0,j,jobs)==200);
    auto q=j; q.cpu=7; assert(p.predict(1,q,jobs)==INF);
    q=j; q.gpu=4; assert(p.predict(1,q,jobs)==INF);
    p.release(0,j);
    assert(p.free_gpu==3 && p.free_cpu==6);
    cout<<"auction, random ties, gain, price, SLA, power integral and gang allocation passed\n";
}
