#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-26 01:37:26
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

module DataIO

using JLD2
using JSON
using Dates
using OrderedCollections

using EtherElems

include("Case.jl")
include("Config.jl")

end
