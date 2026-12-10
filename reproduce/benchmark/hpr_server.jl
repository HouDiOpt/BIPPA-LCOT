using SparseArrays,LinearAlgebra
import HPRLP
BLAS.set_num_threads(1)
function solve_one(folder,tol,limit)
 function vb(name,T)
  return copy(reinterpret(T,read(joinpath(folder,name*".bin"))))
 end
 m,n=parse.(Int,split(read(joinpath(folder,"dims.txt"),String)))
 A=SparseMatrixCSC(m,n,vb("colptr",Int64),vb("rowval",Int64),vb("nzval",Float64))
 p=HPRLP.HPRLP_parameters();p.use_gpu=false;p.presolve="PSLP";p.stoptol=tol;p.time_limit=limit;p.warm_up=true
 model=HPRLP.build_from_Abc(A,vb("c",Float64),vb("al",Float64),vb("au",Float64),vb("lb",Float64),vb("ub",Float64),0.0)
 elapsed=@elapsed r=HPRLP.optimize(model,p)
 for (name,v) in [("x",r.x),("pi",r.y),("rc",r.z)]
  open(joinpath(folder,name*".bin"),"w") do io;write(io,Vector{Float64}(v));end
 end
 open(joinpath(folder,"metrics.txt"),"w") do io
  println(io,r.status);println(io,elapsed);println(io,r.time)
 end
end
println("LCOT_READY");flush(stdout)
for line in eachline(stdin)
 fields=split(line,'|');fields[1]=="QUIT" && break
 try
  solve_one(fields[1],parse(Float64,fields[2]),parse(Float64,fields[3]));println("LCOT_DONE")
 catch err
  showerror(stdout,err,catch_backtrace());println();println("LCOT_FAILED")
 end
 flush(stdout)
end
