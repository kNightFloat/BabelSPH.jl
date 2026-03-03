#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-24 00:44:29
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

module Library

using StaticArrays
import StaticArrays: dot

abstract type AbstractPolicy end

struct Classic <: AbstractPolicy end
struct Symmetric <: AbstractPolicy end
struct DensityWeighted <: AbstractPolicy end
struct Artificial <: AbstractPolicy end

export AbstractPolicy, Classic, Symmetric, DensityWeighted, Artificial

@inline function avoidzero(r::Real, h::Real)
    T = typeof(r)
    return r * r + T(0.01f0) * h * h
end

include("Continuity.jl")
include("Pressure.jl")
include("Viscosity.jl")
include("Thermal.jl")
include("Motion.jl")
include("Wall.jl")

end
