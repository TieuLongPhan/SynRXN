// Exact squared Euclidean nearest cells. Average uniformly over ties at each boundary.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>
using namespace std;
extern "C" void search(int n,int m,int fields,const int *train,const int *query,
        const int *size,const int *offset,const double *lut,const double *targets,
        int workers,double *out){
    atomic<int> next{0};
    vector<thread> pool;
    for(int worker=0;worker<workers;worker++)pool.emplace_back([&](){
        vector<double> dist(n),order(n);
        while(true){
            int i=next++;
            if(i>=m)break;
            for(int j=0;j<n;j++){
                auto *r=train+j*fields;
                auto *q=query+i*fields;
                double a=0,b=0;
                for(int k=0;k<2;k++)a+=lut[offset[k]+q[k]*size[k]+r[k]];
                for(int k=2;k<fields;k++)b+=lut[offset[k]+q[k]*size[k]+r[k]];
                dist[j]=a+b*.25;order[j]=a+b;
            }
            for(int w=0;w<2;w++){
                if(w)dist.swap(order);
                // Track ten smallest distances, then integrate all equally distant answers.
                double top[10];
                fill_n(top,10,1e300);
                for(double v:dist)if(v<top[9]){
                    int pos=9;
                    while(pos>0&&top[pos-1]>v){top[pos]=top[pos-1];--pos;}
                    top[pos]=v;
                }
                int kset[4]={1,3,5,10};
                double less[4]={},eq[4]={};int nl[4]={},ne[4]={};
                for(int j=0;j<n;j++)if(dist[j]<=top[9]+1e-9){
                    for(int s=0;s<4;s++){
                        double delta=dist[j]-top[kset[s]-1];
                        if(delta< -1e-9){less[s]+=targets[j];++nl[s];}
                        else if(abs(delta)<=1e-9){eq[s]+=targets[j];++ne[s];}
                    }
                }
                for(int s=0;s<4;s++)out[i*8+s*2+w]=(less[s]+eq[s]*(kset[s]-nl[s])/ne[s])/kset[s];
            }
        }
    });
    for(auto &t:pool)t.join();
}
