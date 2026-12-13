#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
extern "C" void dposv_(char*,int*,int*,double*,int*,double*,int*,int*);
using namespace std;
using Triple = array<int,3>;
struct Equation {
    double target;
    vector<Triple> terms;
};
struct Model {
    vector<Equation> equations;
    vector<int> slots;
    int size;
    vector<int> fixed;
    double evaluate(const vector<double>& point, double* gram=nullptr,double* grad=nullptr){
        double error=0;
        vector<pair<int,double>> row;
        for(auto& eq:equations){
            double residual=eq.target;
            row.clear();
            for(auto [left,right,out]:eq.terms){
                residual-=point[left]*point[right]*point[out];
                if(gram){
                    row.emplace_back(left,point[right]*point[out]);
                    row.emplace_back(right,point[left]*point[out]);
                    row.emplace_back(out,point[left]*point[right]);
                }
            }
            error+=residual*residual;
            for(auto [idx,value]:row){
                grad[idx]+=residual*value;
                for(auto [col,other]:row) gram[idx*size+col]+=value*other;
            }
        }
        return error;
    }
    double fit(vector<double>& point,int steps,double reg){
        vector<double> gram(size*size),grad(size),matrix,delta,next(size);
        double damping=.1;
        for(int iteration=0;iteration<steps;iteration++){
            fill(gram.begin(),gram.end(),0);
            fill(grad.begin(),grad.end(),0);
            double error=evaluate(point,gram.data(),grad.data());
            if(error<1e-25 || damping>1e9 || (iteration==65 && error>.3)) break;
            for(int idx=0;idx<size;idx++){
                grad[idx]-=reg*point[idx];
                error+=reg*point[idx]*point[idx];
            }
            for(int pos:fixed){
                grad[pos]=0;
                for(int other=0;other<size;other++)gram[pos*size+other]=gram[other*size+pos]=0;
            }
            for(int attempt=0;attempt<12;attempt++){
                matrix=gram;delta=grad;
                for(int idx=0;idx<size;idx++) matrix[idx*(size+1)]+=damping+reg;
                char lower='L';int count=1,info;
                dposv_(&lower,&size,&count,matrix.data(),&size,delta.data(),&size,&info);
                if(info){damping*=10;continue;}
                double predicted=0;
                for(int idx=0;idx<size;idx++){
                    next[idx]=point[idx]+delta[idx];
                    predicted+=delta[idx]*(grad[idx]+damping*delta[idx]);
                }
                double loss=evaluate(next);
                for(double value:next) loss+=reg*value*value;
                if(loss<error){
                    double ratio=(error-loss)/predicted;
                    point.swap(next);
                    damping=max(1e-13,damping*(ratio>.8?.35:ratio<.25?1.8:1));
                    break;
                }
                damping*=4;
            }
        }
        return sqrt(evaluate(point));
    }
};
int main(int argc,char** argv){
    if(argc!=6)return 1;
    ifstream input(argv[1]);
    int order=stoi(argv[2]),rank=stoi(argv[3]),runs=stoi(argv[4]);
    mt19937 generator(stoi(argv[5]));
    normal_distribution<double> normal(0,.75);
    int grade[8];double tensor[512];
    for(int& value:grade){input>>value;value%=order;}
    for(double& value:tensor)if(!(input>>value))return 2;
    double best=1e9;
    for(int run=0;run<runs;run++){
        Model model{};
        int remaining=rank;
        while(remaining){
            int width=order;
            while(width>remaining)width/=2;
            if(width==order && remaining<2*order && run%4==3 && width>1)width/=2;
            int first=generator()%order,second=generator()%order;
            int mask=0;
            if(width==1)mask=order-1;
            else if(width<order)mask=1+generator()%(order-1);
            for(int mode=0;mode<3;mode++)for(int axis=0;axis<8;axis++){
                int diff=grade[axis]^(mode==0?first:mode==1?second:first^second);
                bool active=width==order || (width==1?diff==0:width==2?(diff==0||diff==mask):!__builtin_parity(diff&mask));
                model.slots.push_back(active?int(model.size++):-1);
            }
            remaining-=width;
        }
        if(getenv("CYCLIC")){
            model.slots.clear();model.size=0;
            for(int group=0;group<rank/order/3;group++){
                for(int shift=0;shift<3;shift++)for(int axis=0;axis<24;axis++)
                    model.slots.push_back(model.size+(axis+8*shift)%24);
                model.size+=24;
            }
            for(int cube=0;cube<rank/order%3;cube++){
                for(int axis=0;axis<24;axis++)model.slots.push_back(model.size+axis%8);
                model.size+=8;
            }
        }
        for(int index=0;index<512;index++){
            int left=index/64,right=index/8%8,out=index%8;
            if(grade[left]^grade[right]^grade[out])continue;
            Equation eq{tensor[index],{}};
            for(int base=0;base<model.slots.size();base+=24){
                Triple term{model.slots[base+left],model.slots[base+8+right],model.slots[base+16+out]};
                if(*min_element(term.begin(),term.end())>=0)eq.terms.push_back(term);
            }
            model.equations.push_back(eq);
        }
        vector<double> point(model.size);
        for(double& value:point)value=normal(generator);
        if(run%2)model.fit(point,65,.001);
        double error=model.fit(point,180,0);
        if(getenv("SPARSE") && error<1e-9){
            vector<int> positions(model.size);
            iota(positions.begin(),positions.end(),0);
            int failed=0;
            while(!positions.empty() && failed<10){
                sort(positions.begin(),positions.end(),[&](int first,int second){return abs(point[first])>abs(point[second]);});
                int pos=positions.back();positions.pop_back();
                auto trial=point;trial[pos]=0;model.fixed.push_back(pos);
                double loss=model.fit(trial,100,0);
                if(loss<1e-10){point=trial;error=loss;failed=0;}
                else{model.fixed.pop_back();failed++;}
            }
        }
        if(error<best || error<1e-9){
            best=min(best,error);
            cout.precision(17);cout<<run<<' '<<error<<' ';
            for(int slot:model.slots)cout<<(slot<0?0:point[slot])<<' ';
            cout<<endl;
        }
    }
}
