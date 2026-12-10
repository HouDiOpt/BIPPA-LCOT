using TOML, SHA, Serialization
jvalue(x::AbstractString)="\""*replace(x,'\\'=>"\\\\",'"'=>"\\\"",'\n'=>"\\n",'\r'=>"\\r",'\t'=>"\\t")*"\""
jvalue(x::Bool)=x ? "true" : "false"
jvalue(x::Number)=isfinite(x) ? string(x) : "null"
jvalue(::Nothing)="null"
jvalue(x::AbstractVector)="["*join(jvalue.(x),",")*"]"
jvalue(x::Union{Dict,NamedTuple})="{"*join((jvalue(string(k))*":"*jvalue(v) for (k,v) in pairs(x)),",")*"}"
function atomic_json(path,x)
 open(path*".tmp","w") do io;write(io,jvalue(x));end
 mv(path*".tmp",path;force=true)
end
function load_abc(folder)
 d=TOML.parsefile(joinpath(folder,"input.toml"));m=d["m"];n=d["n"]
 a=Vector{Float64}(undef,m);b=Vector{Float64}(undef,n);C=Matrix{Float64}(undef,m,n)
 read!(joinpath(folder,"a.f64"),a);read!(joinpath(folder,"b.f64"),b);read!(joinpath(folder,"C.f64"),C)
 a,b,C,d
end
