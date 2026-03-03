#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-25 22:50:37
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
const floatheader = EHeader((x = dim, m = 1, u = dim, du = dim, rho = 1, drho = 1, p = 1, dr = 1, h = 1, wv = 1, wv_rho = 1, wv_p = 1))
const nint = length(intheader)
const nfloat = length(floatheader)
const Particle = merge(map(index, (intheader, floatheader))...)

# * ========== box-particles ========== * #
const gap = 0.02f0
const box_len = 4.0f0
const box_height = 3.0f0
const wall_width = 3 * gap
const fluid_len = 1.0f0
const fluid_height = 2.0f0
const x0 = SVector(0.0f0, 0.0f0)

const fluid_box = Rectangle(x0, x0 .+ (fluid_len, fluid_height))
const bottom_wall_box = Rectangle(x0 .- (wall_width, wall_width), x0 .+ (box_len + wall_width, 0.0f0))
const left_wall_box = Rectangle(x0 .- (wall_width, 0.0f0), x0 .+ (0.0f0, box_height))
const right_wall_box = Rectangle(x0 .+ (box_len, 0.0f0), x0 .+ (box_len + wall_width, box_height))

const n_particles_tuple = map(box -> num(box, gap), (fluid_box, bottom_wall_box, left_wall_box, right_wall_box))
const n_particles = sum(n_particles_tuple)

# * ========== particles ========== * #
const dr0 = gap
const h0 = 1.5f0 * dr0
const rho0 = 1000.0f0
const FluidTag = 1
const WallTag = 2

const device = EDevice{Int32, Float32, CPU}()
particles = E2Elems(device, n_particles, (nint, nfloat))
const fluid_slice = 1:n_particles_tuple[1]
const bottom_wall_slice = (n_particles_tuple[1] + 1):(sum(n_particles_tuple[1:2]))
const left_wall_slice = (sum(n_particles_tuple[1:2]) + 1):(sum(n_particles_tuple[1:3]))
const right_wall_slice = (sum(n_particles_tuple[1:3]) + 1):n_particles
const wall_slice = (n_particles_tuple[1] + 1):n_particles

discrete!(fluid_box, gap, @views dataf(particles)[fluid_slice, 1:3])
discrete!(bottom_wall_box, gap, @views dataf(particles)[bottom_wall_slice, 1:3])
discrete!(left_wall_box, gap, @views dataf(particles)[left_wall_slice, 1:3])
discrete!(right_wall_box, gap, @views dataf(particles)[right_wall_slice, 1:3])

dataf(particles)[:, Particle.rho] .= rho0
dataf(particles)[:, Particle.m] .*= dataf(particles)[:, Particle.rho]
dataf(particles)[:, Particle.dr] .= dr0
dataf(particles)[:, Particle.h] .= h0

datai(particles)[:, Particle.alive] .= 1
datai(particles)[fluid_slice, Particle.tag] .= FluidTag
datai(particles)[wall_slice, Particle.tag] .= WallTag
datai(particles)[fluid_slice, Particle.movable] .= 1

# * ========== case  ========== * #
case = DataIO.Case("results/collapse_dry/extrapolation")
mkpath(case)
DataIO.clean!(case)
appendix = DataIO.appendix()
DataIO.save!(case, particles, appendix)
fetch(case)

config_dict = DataIO.configdict()
config_dict["info"]["name"] = "collapse_dry_extrapolation"
config_dict["domain"]["gap"] = 3 * gap
config_dict["domain"]["x1"] = x0 .- (wall_width, wall_width)
config_dict["domain"]["x2"] = x0 .+ (box_len + wall_width, box_height)
config_dict["particle"][1] = OrderedDict("n" => n_particles, "expand" => "x->x", "int" => capacity(intheader), "float" => capacity(floatheader))
config_dict["parameter"] = OrderedDict("dr0" => dr0, "h0" => h0, "rho0" => rho0, "FluidTag" => FluidTag, "WallTag" => WallTag)
DataIO.save(case, config_dict)
