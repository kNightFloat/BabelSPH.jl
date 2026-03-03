#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-25 22:53:31
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

using Pkg

repo_dict = Dict(
    "EtherGeometry.jl" => "https://github.com/kNightFloat/EtherGeometry.jl.git",
    "EtherDevices.jl" => "https://github.com/kNightFloat/EtherDevices.jl.git",
    "EtherElems.jl" => "https://github.com/kNightFloat/EtherElems.jl.git",
    "EtherHeaders.jl" => "https://github.com/kNightFloat/EtherHeaders.jl.git",
    "EtherMaths.jl" => "https://github.com/kNightFloat/EtherMaths.jl.git",
    "EtherArrays.jl" => "https://github.com/kNightFloat/EtherArrays.jl.git",
    "EtherCellNeighbors.jl" => "https://github.com/kNightFloat/EtherCellNeighbors.jl.git",
    "EtherConvs.jl" => "https://github.com/kNightFloat/EtherConvs.jl.git",
)

function main()
    Pkg.activate(joinpath(@__DIR__, ".."))
    for (_, url) in repo_dict
        Pkg.add(url = url)
    end
    Pkg.instantiate()
    Pkg.resolve()
    Pkg.update()
    println(Pkg.status())
end

main()
