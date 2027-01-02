// Decodes RXNMapper's bidirectional attention using its greedy rule.
// Arrays are row-major. Tie order follows numpy.argmax.
#include <vector>
#include <cmath>
#include <algorithm>
extern "C" void decode(int m,int n,const double *base,
                       const int *product,const int *left,int *assignment) {
    std::vector<double> boost(m*n,1.);
    std::fill(assignment,assignment+m,-1);
    for(int k=0;k<m;k++) {
        int p=-1,l=-1;
        double best=0.;
        for(int i=0;i<m;i++) {
            if(assignment[i]>=0)continue;
            double total=0.,largest=0.;
            int arg=-1;
            for(int j=0;j<n;j++) {
                const double a=base[i*n+j]*boost[i*n+j];
                total+=a;
                if(a>largest){arg=j;largest=a;}
            }
            if(total>0. && largest/total>best) {
                best=largest/total;
                p=i;l=arg;
            }
        }
        if(p<0||best<=1.e-8)break;
        assignment[p]=l;
        for(int i=0;i<m;i++) {
            boost[i*n+l]=0.;
            if(product[p*m+i]) for(int j=0;j<n;j++) {
                if(left[l*n+j])boost[i*n+j]*=90.;
            }
        }
    }
}
