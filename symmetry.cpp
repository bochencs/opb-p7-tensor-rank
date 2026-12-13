#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#include <vector>
using namespace std;
using Vector=vector<double>;
using Index=array<int,3>;
struct Equation { double target; vector<Index> terms; };
mutex output;
struct System {
    vector<bool> inputs;
    vector<Equation> equations;
    vector<int> ids;
    int dim=0;
    double eval(const Vector &point, Vector &residual, double *jac) {
        double loss=0;
        for (int row=0; row<equations.size(); ++row) {
            double value=equations[row].target;
            for (auto [left,right,out]:equations[row].terms) {
                value-=point[left]*point[right]*point[out];
                if (jac) {
                    jac[left]+=point[right]*point[out];
                    jac[right]+=point[left]*point[out];
                    jac[out]+=point[left]*point[right];
                }
            }
            if (jac) jac+=dim;
            residual[row]=value;
            loss+=value*value;
        }
        return loss;
    }
    double fit(Vector &point,int steps,double penalty,double grid) {
        int rows=equations.size(),one=1,info;
        Vector jac(rows*dim),gram(dim*dim),residual(rows),trial(dim),delta(dim);
        double damping=.01;
        auto dist=[&](double value,int pos){return grid>0 ? (inputs[pos] ? value-clamp(round(value/grid),-2.,2.)*grid : value*.025) : value;};
        for (int iter=0; iter<steps; ++iter) {
            fill(jac.begin(),jac.end(),0);
            double loss=eval(point,residual,jac.data());
            if (loss<1e-25 && !penalty) break;
            cblas_dsyrk(CblasColMajor,CblasLower,CblasNoTrans,dim,rows,1,jac.data(),dim,0,gram.data(),dim);
            cblas_dgemv(CblasColMajor,CblasNoTrans,dim,rows,1,jac.data(),dim,residual.data(),1,0,delta.data(),1);
            for (int pos=0;pos<dim;++pos) {
                double diff=dist(point[pos],pos);
                loss+=penalty*diff*diff;
                double derivative=grid>0 && !inputs[pos] ? .025 : 1;
                gram[pos*(dim+1)]+=damping+penalty*derivative*derivative;
                delta[pos]-=penalty*diff*derivative;
            }
            char lower='L';
            dposv_(&lower,&dim,&one,gram.data(),&dim,delta.data(),&dim,&info);
            if (info) break;
            for (int pos=0;pos<dim;++pos) trial[pos]=point[pos]+delta[pos];
            double test=eval(trial,residual,nullptr);
            for (int pos=0;pos<dim;++pos) test+=penalty*pow(dist(trial[pos],pos),2);
            if (test<loss) {
                point.swap(trial);
                damping=max(1e-14,damping*.4);
                if (loss-test<1e-13*loss) break;
            } else if ((damping*=4)>1e7) break;
        }
        return eval(point,residual,nullptr);
    }
};

int main(int argc,char **argv) {
    if (argc<7) return 1;
    string name=argv[1];
    int starts=stoi(argv[2]),workers=stoi(argv[3]),first=stoi(argv[4]),order=stoi(argv[5]);
    if (workers<1 || workers>8 || (order!=2 && order!=4 && order!=8)) return 1;
    vector<int> sizes;
    string label=name+"-"+argv[5];
    for (int arg=6;arg<argc;++arg) {
        sizes.push_back(stoi(argv[arg]));
        if (sizes.back()>order || sizes.back()<1 || (sizes.back() & (sizes.back()-1))) return 1;
        label+=argv[arg];
    }
    ifstream input("scratch/"+name);
    int degrees[8];
    for (int &degree:degrees) {
        if (!(input>>degree)) return 2;
        degree%=order;
    }
    vector<Index> coords;
    System model;
    for (int idx=0;idx<512;++idx) {
        double value;
        if (!(input>>value)) return 2;
        int row=idx/64,col=idx/8%8,depth=idx%8;
        if ((degrees[row]^degrees[col]^degrees[depth])==0) {
            coords.push_back({row,col,depth});
            model.equations.push_back({value,{}});
        } else if (value) return 3;
    }
    vector<thread> pool;
    for (int worker=0;worker<workers;++worker) pool.emplace_back([&,worker]{
        for (int seed=first+worker;seed<first+starts;seed+=workers) {
            mt19937 engine(seed);
            System sys=model;
            for (int size:sizes) {
                int mask=1;
                while (__builtin_popcount(mask)<size) {
                    int shift=engine()%order;
                    for (int bit=0;bit<order;++bit) if ((mask>>bit)&1) mask|=1<<(bit^shift);
                }
                int left=engine()%order,right=engine()%order;
                int shifts[]={left,right,left^right};
                int base=sys.ids.size();
                for (int shift:shifts) for (int degree:degrees) {
                    if ((mask>>(shift^degree))&1) sys.inputs.push_back(sys.ids.size()%24<16);
                    sys.ids.push_back((mask>>(shift^degree))&1 ? sys.dim++ : -1);
                }
                for (int row=0;row<coords.size();++row) {
                    auto [aa,bb,cc]=coords[row];
                    Index term={sys.ids[base+aa],sys.ids[base+8+bb],sys.ids[base+16+cc]};
                    if (*min_element(term.begin(),term.end())>=0) sys.equations[row].terms.push_back(term);
                }
            }
            normal_distribution<double> normal(0,.75);
            Vector point(sys.dim);
            for (double &value:point) value=normal(engine);
            if (getenv("GRID")) {
                sys.fit(point,50,.02,0);
                for (double penalty:{.05,.2,.8,3.,12.,60.}) sys.fit(point,35,penalty,1);
                for (int pos=0;pos<sys.dim;++pos) if (sys.inputs[pos]) point[pos]=round(point[pos]);
                Vector residual(coords.size());
                double loss=sys.eval(point,residual,nullptr);
                if (loss>.1) continue;
                string tag="scratch/"+label+"-"+to_string(seed)+".grid";
                ofstream file(tag);
                file.precision(17);
                for (int id:sys.ids) file<<(id<0?0:point[id])<<' ';
                lock_guard<mutex> lock(output);
                cout<<tag<<' '<<loss<<endl;
                continue;
            }
            sys.fit(point,75,.001,0);
            double loss=sys.fit(point,150,0,0);
            if (loss>1e-14) continue;
            string tag="scratch/"+label+"-"+to_string(seed);
            auto save=[&](string suffix){
                ofstream file(tag+suffix);
                file.precision(17);
                for (int id:sys.ids) file<<(id<0?0:point[id])<<' ';
            };
            save(".raw");
            for (double grid:{1.,.5,.25}) {
                sys.fit(point,80,.02,grid);
                sys.fit(point,80,.00001,grid);
                loss=sys.fit(point,80,0,0);
                save("."+to_string(int(1/grid)));
            }
            lock_guard<mutex> lock(output);
            cout<<tag<<' '<<loss<<endl;
        }
    });
    for (auto &worker:pool) worker.join();
}
