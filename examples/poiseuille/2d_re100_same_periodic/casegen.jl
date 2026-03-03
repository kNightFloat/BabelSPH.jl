#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-03-03 20:03:58
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

using StaticArrays
using KernelAbstractions
using OrderedCollections

using EtherGeometry
using EtherDevices
using EtherHeaders
using EtherElems
using BabelSPH

const dim = 2

# * ========== particle properties ========== * #
const intheader = EHeader((alive = 1, tag = 1, movable = 1, cellindex = 1, ncount = 1, nindex = 50))
const floatheader = EHeader((x = dim, m = 1, u = dim, du = dim, rho = 1, drho = 1, p = 1, dr = 1, h = 1, wv = 1, wv_rho = 1))
const nint = length(intheader)
const nfloat = length(floatheader)
const Particle = merge(map(index, (intheader, floatheader))...)

# * ========== box-particles ========== * #
const x0 = SVector(0.0f0, 0.0f0)
const pipe_width = 0.01f0
const pipe_length = 4 * pipe_width
const gap = pipe_width / 32
const wall_width = 3 * gap

const particle_box = Rectangle(x0 .- (0, wall_width), x0 .+ (pipe_length, pipe_width + wall_width))
const fluid_box = Rectangle(x0, x0 .+ (pipe_length, pipe_width))

const n_particles = num(particle_box, gap)

# * ========== particles ========== * #
const dr0 = gap
const h0 = 1.5f0 * dr0
const rho0 = 1e3
const FluidTag = 1
const WallTag = 2

const L0 = pipe_width
const reynoldsnumber = 100.0
const mu0 = 1e-3
const mu20 = 2 * mu0
const Umean = reynoldsnumber * mu0 / (rho0 * L0)
const Umax = 1.5 * Umean
const ax = 12 * mu0 * Umean / (L0 * L0) / rho0
const g = SVector(ax, 0.0)
const c0 = 10 * Umax
const p0 = 0.005 * rho0 * c0 * c0

const device = EDevice{Int32, Float32, CPU}()
particles = E2Elems(device, n_particles, (nint, nfloat))

discrete!(particle_box, gap, @views dataf(particles)[:, 1:3])
@inline function isfluid(x)
    x_ = SVector(x[1], x[2])
    return inside(fluid_box, x_)
end
const fluid_slice = findall(i -> isfluid(@views dataf(particles)[i, 1:2]), 1:n_particles)
const wall_slice = setdiff(1:n_particles, fluid_slice)

dataf(particles)[:, Particle.rho] .= rho0
dataf(particles)[:, Particle.m] .*= dataf(particles)[:, Particle.rho]
dataf(particles)[:, Particle.dr] .= dr0
dataf(particles)[:, Particle.h] .= h0
dataf(particles)[:, Particle.p] .= p0

datai(particles)[:, Particle.alive] .= 1
datai(particles)[fluid_slice, Particle.tag] .= FluidTag
datai(particles)[wall_slice, Particle.tag] .= WallTag
datai(particles)[fluid_slice, Particle.movable] .= 1

# * ========== case  ========== * #
case = DataIO.Case("results/poiseuille/2d_re100_same_periodic")
mkpath(case)
DataIO.clean!(case)
appendix = DataIO.appendix()
DataIO.save!(case, particles, appendix)
fetch(case)

config_dict = DataIO.configdict()
config_dict["info"]["name"] = "poiseuille_2d_re100_same_periodic"
config_dict["domain"]["gap"] = 3 * gap
config_dict["domain"]["x1"] = x0 .- (0, wall_width)
config_dict["domain"]["x2"] = x0 .+ (pipe_length, pipe_width + wall_width)
config_dict["particle"][1] = OrderedDict("n" => n_particles, "expand" => "x->x", "int" => capacity(intheader), "float" => capacity(floatheader))
config_dict["parameter"] = OrderedDict(
    "dr0" => dr0,
    "h0" => h0,
    "rho0" => rho0,
    "FluidTag" => FluidTag,
    "WallTag" => WallTag,
    "L0" => L0,
    "p0" => p0,
    "reynoldsnumber" => reynoldsnumber,
    "mu0" => mu0,
    "Umean" => Umean,
    "Umax" => Umax,
    "ax" => ax,
    "c0" => c0,
)
DataIO.save(case, config_dict)
