#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-03-03 20:35:00
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

# * ========== packages ========== * #
using StaticArrays
using ProgressMeter
using KernelAbstractions
using oneAPI

using BabelSPH
using BabelSPH.Macro
using BabelSPH.Macro: @i, @j
using BabelSPH.Macro: @idata, @fdata
using BabelSPH.Library
using EtherHeaders
using EtherDevices
using EtherCellNeighbors
using EtherElems
using EtherConvs
using EtherArrays

# * ========== int, float, backend ========== * #
const Ti = Int32
const Tf = Float32
const Tb = oneAPIBackend
const n_threads = 256

# * ========== case ========== * #
case = DataIO.Case(joinpath("results", "poiseuille", "2d_re100_same_periodic"))
config_dict = DataIO.configdict(case)
DataIO.read!(case)

# * ========== neighbor ========== * #
const domain = Domain{Ti, Tf}(config_dict["domain"]["gap"], config_dict["domain"]["x1"], config_dict["domain"]["x2"])
const periodic = Periodic2D{true, false}()
const search = RecordIndex()
neighbor = Neighbor(Tb(), domain; max_per_cell = 50)
apply!(periodic, domain, neighbor)
const N = 2

# * ========== header namedtuple ========== * #
const intheader = EHeader(config_dict["particle"][1]["int"] |> dict2nt)
const floatheader = EHeader(config_dict["particle"][1]["float"] |> dict2nt)
const nint = length(intheader)
const nfloat = length(floatheader)
const Particle = merge(map(index, (intheader, floatheader))...)

# * ========== particles ========== * #
const host = EDevice{Ti, Tf, CPU}()
const device = EDevice{Ti, Tf, Tb}()
const expand = eval(Meta.parse(config_dict["particle"][1]["expand"]))
hps = E2Elems(host, config_dict["particle"][1]["n"], (nint, nfloat); expand = expand)
dps = E2Elems(device, config_dict["particle"][1]["n"], (nint, nfloat); expand = expand)

# * ========== constants ========== * #
const parameters = config_dict["parameter"] |> dict2nt
const dr0 = parameters.dr0 |> Tf
const h0 = parameters.h0 |> Tf
const rho0 = parameters.rho0 |> Tf
const FluidTag = parameters.FluidTag |> Ti
const WallTag = parameters.WallTag |> Ti
const L0 = parameters.L0 |> Tf
const p0 = parameters.p0 |> Tf

const reynoldsnumber = parameters.reynoldsnumber |> Tf
const mu0 = parameters.mu0 |> Tf
const mu20 = mu0 * 2
const Umean = parameters.Umean |> Tf
const Umax = parameters.Umax |> Tf
const ax = parameters.ax |> Tf
const g = SVector(ax, 0.0) .|> Tf
const c0 = parameters.c0 |> Tf
const c02 = c0 * c0
@inline eos(rho::Real) = c02 * (rho - rho0) + p0
const conv = SPHConvs.WendlandC2{Tf, N}()

const ts = 100.0 |> Tf
const dt = 2 * 0.1 * h0 / c0 |> Tf
const nsteps = ceil(Int, ts / dt)
const output_interval = 800
const filter_interval = 20

# * ========== register macro ========== * #
registerindex.(String.(keys(Particle)), "Particle") .|> eval
registerint.(String.(keys(intheader)), "Particle"; data = "iElems") .|> eval
registerfloat.(String.(keys(floatheader)), "Particle"; data = "fElems") .|> eval

# * ========== kernels ========== * #
@inline function criterion(@criterion_args)
    return radius(@criterion_args) && !(@tag(@i) == WallTag && @tag(@j) == WallTag)
end

@kernel function nlocate!(@elems_neighbor)
    idx = @index(Global)
    @with_alive Particle locate!(domain, @i, Particle, @elems_neighbor)
end

@kernel function nsearch!(@elems_neighbor)
    idx = @index(Global)
    @inbounds @with_alive Particle begin
        search!(domain, @i, Particle, periodic, search, criterion, @elems_neighbor)
        #! format: off
        xi = E2Vector{N}(@i, @x, @fdata); ui = E2Vector{N}(@i, @u, @fdata)
        #! format: on
        @with_neighbors Particle begin
            #! format: off
            xj = E2Vector{N}(@j, @x, @fdata); uj = E2Vector{N}(@j, @u, @fdata)
            x = xi .- xj; correct!(domain, periodic, x, @cellindex(@i), @cellindex(@j));
            r = StaticArrays.norm(x); dw = SPHConvs.dW(conv, r, h0)
            #! format: on
            if @tag(@i) == FluidTag && @tag(@j) == FluidTag
                @drho(@i) += Library.continuity(Classic(), @m(@j), (ui, uj), x, r, dw)
            elseif @tag(@i) == FluidTag && @tag(@j) == WallTag
                @drho(@i) += Library.continuity(Symmetric(), @rho(@i), @m(@j)/@rho(@j), (ui, uj), x, r, dw)
            elseif @tag(@i) == WallTag && @tag(@j) == FluidTag
                @drho(@i) += Library.continuity(Symmetric(), @rho(@i), @m(@j)/@rho(@j), (ui, uj), x, r, dw)
            end
        end
    end
end

@kernel function pressure!(@elems)
    idx = @index(Global)
    @inbounds @with_alive Particle begin
        @rho(@i) += @drho(@i) * dt
        @p(@i) = eos(@rho(@i))
        @drho(@i) = 0
    end
end

@kernel function force!(@elems)
    idx = @index(Global)
    @inbounds @with_alive Particle begin
        #! format: off
        xi = E2Vector{N}(@i, @x, @fdata); ui = E2Vector{N}(@i, @u, @fdata); dui = E2Vector{N}(@i, @du, @fdata)
        #! format: on
        if @tag(@i) == FluidTag
            @with_neighbors Particle begin
                #! format: off
                xj = E2Vector{N}(@j, @x, @fdata); uj = E2Vector{N}(@j, @u, @fdata)
                x = xi .- xj; correct!(domain, periodic, x, @cellindex(@i), @cellindex(@j));
                r = StaticArrays.norm(x); dw = SPHConvs.dW(conv, r, h0)
                coeff = Tf(0.01) * SPHConvs.W(conv, r, h0) / SPHConvs.W(conv, dr0, h0)
                #! format: on
                if @tag(@j) == FluidTag
                    dui .+= Library.pressure(Classic(), @m(@j), (@rho(@i), @rho(@j)), (@p(@i), @p(@j)), x, r, dw; coeff = coeff)
                    dui .+= Library.viscosity(Classic(), @m(@j), (@rho(@i), @rho(@j)), (ui, uj), r, dw; mu = mu0, h = h0)
                elseif @tag(@j) == WallTag
                    dui .+= Library.pressure(Symmetric(), @m(@j), (@rho(@i), @rho(@j)), (@p(@i), @p(@j)), x, r, dw; coeff = coeff)
                    dui .+= Library.viscosity(Classic(), @m(@j), (@rho(@i), @rho(@j)), (ui, uj), r, dw; mu = mu20, h = h0)
                end
            end
        end
    end
end

@kernel function move!(@elems)
    idx = @index(Global)
    @inbounds @with_alive Particle begin
        if @tag(@i) == FluidTag
            #! format: off
            xi = E2Vector{N}(@i, @x, @fdata); ui = E2Vector{N}(@i, @u, @fdata); dui = E2Vector{N}(@i, @du, @fdata)
            #! format: on
            Library.move!(xi, ui, dui; dt = dt, g = g)
            xi .= circulate!(domain, periodic, xi)
            @cellindex(@i) = p2lindex(domain, xi)
        end
    end
end

@kernel function filter1!(@elems)
    idx = @index(Global)
    @inbounds @with_alive Particle begin
        xi = E2Vector{N}(@i, @x, @fdata)
        if @tag(@i) == FluidTag
            @with_neighbors Particle begin
                #! format: off
                xj = E2Vector{N}(@j, @x, @fdata)
                x = xi .- xj; correct!(domain, periodic, x, @cellindex(@i), @cellindex(@j));
                r = StaticArrays.norm(x); w = SPHConvs.W(conv, r, h0)
                #! format: on
                if @tag(@j) == FluidTag
                    wv, wv_rho = Library.densityfilter(@m(@j)/@rho(@j), @rho(@j), w)
                    @wv(@i) += wv
                    @wv_rho(@i) += wv_rho
                end
            end
        end
    end
end

@kernel function filter2!(@elems)
    idx = @index(Global)
    @inbounds @with_alive Particle begin
        if @tag(@i) == FluidTag
            wv = SPHConvs.W(conv, Tf(0), h0) * @m(@i) / @rho(@i)
            @wv(@i) += wv
            @wv_rho(@i) += wv * @rho(@i)
            @rho(@i) = @wv_rho(@i) / @wv(@i)
            @wv(@i) = 0
            @wv_rho(@i) = 0
        end
    end
end

# * ========== register kernels ========== * #
const n_particles = length(hps)
ker_nlocate! = nlocate!(Tb(), n_threads, (n_particles,))
ker_nsearch! = nsearch!(Tb(), n_threads, (n_particles,))
ker_pressure! = pressure!(Tb(), n_threads, (n_particles,))
ker_force! = force!(Tb(), n_threads, (n_particles,))
ker_move! = move!(Tb(), n_threads, (n_particles,))
ker_filter1! = filter1!(Tb(), n_threads, (n_particles,))
ker_filter2! = filter2!(Tb(), n_threads, (n_particles,))

# * ========== main ========== * #
function main(step = 0)
    appendix = DataIO.appendix()
    mkpath(case)
    DataIO.load!(case, hps; appendix = appendix, step = step)
    t = appendix["TimeValue"] |> Tf
    step = appendix["TMSTEP"]
    write_step = appendix["WriteStep"]
    copyto!(dps, hps)
    progress = ProgressMeter.ProgressThresh(0.0; desc = "Left:", dt = 0.5, showspeed = true)
    while t < ts
        t += dt
        step += 1
        clean!(neighbor)
        @device_sync Tb() ker_nlocate!(Data(dps)..., Data(neighbor)..., ndrange = size(dps))
        @device_sync Tb() ker_nsearch!(Data(dps)..., Data(neighbor)..., ndrange = size(dps))
        @device_sync Tb() ker_pressure!(Data(dps)..., ndrange = size(dps))
        @device_sync Tb() ker_force!(Data(dps)..., ndrange = size(dps))
        @device_sync Tb() ker_move!(Data(dps)..., ndrange = size(dps))
        if step % filter_interval == 0
            @device_sync Tb() ker_filter1!(Data(dps)..., ndrange = size(dps))
            @device_sync Tb() ker_filter2!(Data(dps)..., ndrange = size(dps))
        end
        if step % output_interval == 0
            write_step += 1
            appendix["TimeValue"] = t
            appendix["TMSTEP"] = step
            appendix["WriteStep"] = write_step
            fetch(case)
            copyto!(hps, dps)
            DataIO.save!(case, hps, appendix)
        end
        percent = t / ts
        update!(
            progress,
            1 - percent;
            showvalues = [("TimeValue", t), ("TMSTEP", step), ("WriteStep", write_step), ("Percentage %", percent * 100)],
            valuecolor = :green,
        )
    end
    fetch(case)
end
