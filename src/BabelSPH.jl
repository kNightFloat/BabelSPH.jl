#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-24 00:34:30
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

module BabelSPH

include("Library/Library.jl")
include("Macro/Macro.jl")
include("DataIO/DataIO.jl")

export Library
export DataIO

end # module BabelSPH
