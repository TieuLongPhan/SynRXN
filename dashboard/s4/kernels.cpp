// CPU kernels. Only training responses are passed to either learner.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <random>
#include <thread>
#include <vector>
#include <limits>
using namespace std;

template<class F>
void parallel_items(int count,int jobs,F fn){
    atomic<int> pos{0};
    vector<thread> pool;
    for(int n=0;n<jobs;++n) pool.emplace_back([&](){
        for(;;){int i=pos++;if(i>=count)break;fn(i);}
    });
    for(auto &t:pool)t.join();
}

struct Split {
    double value;
    int feature,cut,lo,hi;
};
using Tree=vector<Split>;
using Forest=vector<Tree>;
struct Stat {double w=0,y=0;int count=0;};
struct Training{
    int n,binary,nums,stride,leaf;
    const int *ptr,*col,*train;
    const uint16_t *bins;
    const uint8_t *bits;
    const double *y,*weight;
    double fraction;
    int fields,nvalues;
    const int *codes;
    bool left(int i,int f,int threshold) const{
        return f<binary ? !bits[i*binary+f] : bins[i*nums+(f-binary)]<=threshold;
    }
};

struct Builder{
    const Training &d;
    Tree &tree;
    mt19937 rng;
    vector<Stat> cache;
    vector<int> used,active;
    vector<Stat> agg;
    vector<int> p;
    vector<double> w,wy;
    Builder(const Training &data, Tree &out, uint32_t seed):d(data),tree(out),rng(seed),
        cache(d.binary+d.nums*d.stride),agg(d.nvalues),w(d.n),wy(d.n){
        uniform_int_distribution<int> dist(0,d.n-1);
        for(int i=0;i<d.n;i++)w[dist(rng)]+=1;
        for(int j=0;j<d.n;j++)if(w[j]){
            p.push_back(j);w[j]*=d.weight[j];wy[j]=w[j]*d.y[j];
        }
        tree.reserve(2048);
        node(0,p.size());
    }
    int node(int start,int stop){
        int id=tree.size(),size=stop-start;
        double W=0,Y=0;
        bool pure=true;
        double first=d.y[p[start]];
        for(int i=start;i<stop;i++){
            int j=p[i];W+=w[j];Y+=wy[j];pure&=d.y[j]==first;
        }
        tree.push_back({Y/W,-1,0,0,0});
        if(pure||size<2*d.leaf)return id;
        used.clear();
        active.clear();
        // Many rows share a molecular graph. Sum samples per field value first.
        for(int i=start;i<stop;i++){
            int j=p[i],r=d.train[j];
            for(int k=0;k<d.fields;k++){
                int code=d.codes[r*d.fields+k];
                Stat &s=agg[code];
                if(!s.count)active.push_back(code);
                s.count++;s.w+=w[j];s.y+=wy[j];
            }
            for(int k=0;k<d.nums;k++){
                Stat &s=cache[d.binary+k*d.stride+d.bins[r*d.nums+k]];
                s.count++;s.w+=w[j];s.y+=wy[j];
            }
        }
        for(int code:active){
            const Stat &v=agg[code];
            if(v.count<size)for(int i=d.ptr[code];i<d.ptr[code+1];i++){
                int f=d.col[i];Stat &s=cache[f];
                if(!s.count)used.push_back(f);
                s.count+=v.count;s.w+=v.w;s.y+=v.y;
            }
            agg[code]={};
        }
        // Sequential hypergeometric sampling, including implicit zero columns.
        int remaining=d.binary+d.nums, quota=max(1,int(remaining*d.fraction));
        auto sample=[&](){
            if(d.fraction==1.)return true;
            bool use=uint64_t(rng())*remaining < (uint64_t(quota)<<32);
            remaining--;quota-=use;return use;
        };
        double best=-1;
        int feat=-1,cut=-1;
        bool selected=false;
        auto offer=[&](int f,int threshold,const Stat &s,bool chosen){
            if(s.count<d.leaf||size-s.count<d.leaf||(!chosen&&selected))return;
            double a=s.y*W-Y*s.w;
            double score=a*a/(s.w*(W-s.w));
            if((chosen&&!selected)||score>best){
                selected=chosen;best=score;feat=f;cut=threshold;
            }
        };
        for(int f:used){
            offer(f,0,cache[f],sample());cache[f]={};
        }
        for(int k=0;k<d.nums;k++){
            int base=d.binary+k*d.stride;
            Stat s;bool chosen=sample();
            for(int b=0;b<d.stride;b++){
                Stat &v=cache[base+b];if(!v.count)continue;
                s.w+=v.w;s.y+=v.y;s.count+=v.count;
                offer(d.binary+k,b,s,chosen);v={};
            }
        }
        if(feat<0||best<=1e-18)return id;
        int mid=partition(p.begin()+start,p.begin()+stop,[&](int j){
            return d.left(d.train[j],feat,cut);
        })-p.begin();
        if(min(mid-start,stop-mid)<d.leaf)throw runtime_error("invalid split");
        tree[id].feature=feat;tree[id].cut=cut;
        int lo=node(start,mid),hi=node(mid,stop);
        tree[id].lo=lo;tree[id].hi=hi;
        return id;
    }
};

extern "C" void* grow(int n,int binary,int nums,int stride,int leaf,const int *ptr,const int *col,
        const int *train,const uint16_t *bins,const uint8_t *bits,const double *y,const double *weights,
        double fraction,int trees,int seed,int jobs,int fields,int nvalues,const int *codes){
    Training d{n,binary,nums,stride,leaf,ptr,col,train,bins,bits,y,weights,fraction,fields,nvalues,codes};
    auto result=new Forest(trees);
    parallel_items(trees,jobs,[&](int k){
        Builder run(d,(*result)[k],uint32_t(seed)*314159u+k);
    });
    return result;
}
extern "C" void forest_predict(Forest *f,int n,int binary,int nums,const int *idx,const uint16_t *bins,
        const uint8_t *bits,double *out,int jobs){
    parallel_items(n,jobs,[&](int i){
        int j=idx[i];double v=0;
        for(const Tree &tree:*f){
            int k=0;
            while(tree[k].feature>=0){
                const auto &s=tree[k];int a=s.feature;
                bool left=a<binary?!bits[j*binary+a]:bins[j*nums+a-binary]<=s.cut;
                k=left?s.lo:s.hi;
            }
            v+=tree[k].value;
        }
        out[i]=v/f->size();
    });
}
extern "C" void free_forest(Forest *ptr){delete ptr;}

