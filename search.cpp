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
using Vector = vector<double>;
struct Entry { int row, col, depth; double weight, target; };
vector<Entry> entries;
int triples, cubes, sizeVars, rows;
bool full;
double tensor[512];
mutex output;

double unrestricted(const Vector &point, Vector &residual, Vector *gram, Vector *delta) {
    copy(tensor,tensor+512,residual.begin());
    for (int base=0; base<sizeVars; base+=24) {
        for (int pair=0; pair<64; ++pair) {
            double factor=point[base+pair/8]*point[base+8+pair%8];
            for (int axis=0; axis<8; ++axis) residual[8*pair+axis]-=factor*point[base+16+axis];
        }
    }
    double loss=0;
    for (double value : residual) loss+=value*value;
    if (!gram) return loss;
    fill(delta->begin(),delta->end(),0);
    fill(gram->begin(),gram->end(),0);
    for (int base=0; base<sizeVars; base+=24) {
        for (int pair=0; pair<64; ++pair) {
            int left=base+pair/8, right=base+8+pair%8;
            double dot=0, factor=point[left]*point[right];
            for (int axis=0; axis<8; ++axis) {
                double value=residual[pair*8+axis];
                dot+=value*point[base+16+axis];
                (*delta)[base+16+axis]+=value*factor;
            }
            (*delta)[left]+=dot*point[right];
            (*delta)[right]+=dot*point[left];
        }
        for (int other=base; other<sizeVars; other+=24) {
            double dots[3]={};
            for (int axis=0; axis<24; ++axis) dots[axis/8]+=point[base+axis]*point[other+axis];
            for (int mode=0; mode<3; ++mode) for (int alt=0; alt<3; ++alt) {
                if (base==other && mode>alt) continue;
                double *block=gram->data()+(base+8*mode)*sizeVars+other+8*alt;
                if (mode==alt) {
                    double value=dots[(mode+1)%3]*dots[(mode+2)%3];
                    for (int axis=0; axis<8; ++axis) block[axis*(sizeVars+1)]=value;
                } else {
                    for (int col=0; col<8; ++col) {
                        double value=dots[3-mode-alt]*point[other+8*mode+col];
                        for (int row=0; row<8; ++row) block[col*sizeVars+row]=value*point[base+8*alt+row];
                    }
                }
            }
        }
    }
    return loss;
}

double evaluate(const Vector &point, Vector &residual, double *jac) {
    double loss = 0;
    for (int index = 0; index < rows; ++index) {
        auto [row, col, depth, weight, target] = entries[index];
        double value = -target;
        double *line = jac ? jac + index * sizeVars : nullptr;
        for (int term = 0; term < triples + cubes; ++term) {
            int base = term < triples ? term * 24 : triples * 24 + (term-triples)*8;
            int count = term < triples ? 3 : 1;
            for (int shift = 0; shift < count; ++shift) {
                int left = base + row + 8*shift;
                int right = base + col + 8*((shift+1)%count);
                int out = base + depth + 8*((shift+2)%count);
                value += point[left]*point[right]*point[out];
                if (line) {
                    line[left] += weight*point[right]*point[out];
                    line[right] += weight*point[left]*point[out];
                    line[out] += weight*point[left]*point[right];
                }
            }
        }
        residual[index] = value*weight;
        loss += residual[index]*residual[index];
    }
    return loss;
}

double optimize(Vector &point, int steps, double penalty, double grid) {
    int dim = sizeVars, one = 1, info;
    Vector jac(rows*dim), gram(dim*dim), residual(rows), trial(dim), delta(dim), next(rows);
    double damping = .01, loss = 0;
    auto cost = [&](double value) {
        if (grid<0) return penalty*log1p(value*value/(grid*grid));
        double distance = grid ? value-round(value/grid)*grid : value;
        return penalty*distance*distance;
    };
    for (int iter = 0; iter < steps; ++iter) {
        if (full) loss=unrestricted(point,residual,&gram,&delta);
        else {
        fill(jac.begin(), jac.end(), 0);
        loss = evaluate(point, residual, jac.data());
        if (loss < 1e-25 && !penalty) break;
        cblas_dsyrk(CblasColMajor,CblasLower,CblasNoTrans,dim,rows,1,jac.data(),dim,0,gram.data(),dim);
        cblas_dgemv(CblasColMajor,CblasNoTrans,dim,rows,-1,jac.data(),dim,residual.data(),1,0,delta.data(),1);
        }
        if (loss < 1e-25 && !penalty) break;
        for (int pos = 0; pos < dim; ++pos) {
            loss += cost(point[pos]);
            double strength=grid<0 ? penalty/(grid*grid+point[pos]*point[pos]) : penalty;
            gram[pos*(dim+1)] += damping + strength;
            delta[pos] -= strength*(grid>0 ? point[pos]-round(point[pos]/grid)*grid : point[pos]);
        }
        char lower = 'L';
        dposv_(&lower,&dim,&one,gram.data(),&dim,delta.data(),&dim,&info);
        if (info) break;
        for (int pos = 0; pos < dim; ++pos) trial[pos] = point[pos]+delta[pos];
        double test = full ? unrestricted(trial,next,nullptr,nullptr) : evaluate(trial,next,nullptr);
        for (double value : trial) test += cost(value);
        if (test < loss) {
            point.swap(trial);
            damping = max(1e-13,damping*.45);
            if (loss-test < 1e-12*loss) break;
        } else if ((damping *= 4) > 1e8) break;
    }
    return full ? unrestricted(point,residual,nullptr,nullptr) : evaluate(point,residual,nullptr);
}

int main(int argc, char **argv) {
    if (argc != 7) return 1;
    string name = argv[1];
    ifstream input("scratch/"+name);
    triples = stoi(argv[2]); cubes = stoi(argv[3]);
    int starts = stoi(argv[4]), workers = stoi(argv[5]), first = stoi(argv[6]);
    if (workers<1 || workers>8 || triples<1 || triples>64 || cubes < -1 || cubes>64) return 1;
    full = cubes == -1;
    sizeVars = 24*triples + (full ? 0 : 8*cubes);
    for (int index = 0; index < 512; ++index) {
        double target;
        if (!(input >> target)) return 2;
        tensor[index]=target;
        int row=index/64, col=index/8%8, depth=index%8;
        if (index <= 64*col+8*depth+row && index <= 64*depth+8*row+col)
            entries.push_back({row,col,depth,row==depth && row==col ? 1. : sqrt(3.),target});
    }
    rows = full ? 512 : entries.size();
    vector<thread> pool;
    for (int worker=0; worker<workers; ++worker) pool.emplace_back([&,worker]{
        for (int seed=first+worker; seed<first+starts; seed+=workers) {
            mt19937 engine(seed);
            normal_distribution<double> normal(0,.4);
            Vector point(sizeVars);
            for (double &value : point) value = normal(engine);
            if (getenv("SHORT") || seed%2) optimize(point,80,.002,0);
            else optimize(point,100,.003,-.15);
            double loss = optimize(point,350,0,0);
            string tag = name+"_"+to_string(triples)+"_"+to_string(cubes)+"_"+to_string(seed);
            auto save = [&](string suffix) {
                ofstream file("scratch/"+tag+suffix);
                file.precision(17);
                for (double value : point) file << value << ' ';
            };
            if (getenv("SHORT")) {
                if (loss>1e-17) continue;
                save(".raw");
            } else if (loss < 1e-4) {
                save(".raw");
                for (double scale : {.2,.08,.03,.01,.003,.0003,.00001})
                    optimize(point,100,scale*scale*.05,-scale);
                loss=optimize(point,60,0,0);
                save(".sparse");
            }
            lock_guard<mutex> lock(output);
            cout << tag << ' ' << loss << endl;
        }
    });
    for (auto &worker : pool) worker.join();
}
