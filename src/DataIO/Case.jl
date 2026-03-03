#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-26 01:41:29
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

# https://juliaio.github.io/JLD2.jl/dev/compression/
# - CodecZlib.ZlibCompressor: the default as it is widely used
# - CodecBzip2.Bzip2Compressor: can often times be faster
# - CodecLz4.Lz4Compressor: fast, but not compatible to the LZ4 shipped by HDF5
# - CodecZstd.ZstdCompressor: fast, wide range of compression size vs speed trade-offs
# * memo: when using python, `h5py` with `hdf5plugin` are required at the same time to read the compressed data.
# ! warning: compress may largely slow down the output speed, in case that frequent output step is not recommended
# * memo: 2025-02-06, https://juliaio.github.io/JLD2.jl/dev/compression/
# *       JLD2.jl seems to have concluded packages above as:
# *         - JLD2.Shuffle()
# *         - JLD2.Deflate()
# *         - JLD2.ZlibFilter()
# *         - JLD2.Bzip2Filter()
# *         - JLD2.Lz4Filter()
const kCompressor = JLD2.ZstdFilter() # * default compressor for JLD2, can be set to `nothing` to disable compression

@inline function appendix(; dicttype = OrderedDict)
    return dicttype("TMSTEP" => 0, "TimeValue" => 0.0f0, "TimeStamp" => "", "WriteStep" => 0)
end

abstract type AbstractCase end

@inline function path(c::AbstractCase)
    return getfield(c, :path_)
end

@inline function digits(c::AbstractCase)
    return getfield(c, :digits_)
end

@inline function rawfilenames(c::AbstractCase)
    return getfield(c, :raw_filenames_)
end

@inline function tasks(c::AbstractCase)
    return getfield(c, :tasks_)
end

@inline function configpath(c::AbstractCase)
    return joinpath(path(c), "config")
end

@inline function rawpath(c::AbstractCase)
    return joinpath(path(c), "raw")
end

@inline function vtppath(c::AbstractCase)
    return joinpath(path(c), "vtp")
end

@inline function rawfilename(c::AbstractCase, step::Integer)
    return joinpath(rawpath(c), string("step_", string(step, pad = digits(c)), ".jld2"))
end

@inline function clean!(c::AbstractCase)
    if isdir(rawpath(c))
        rm(rawpath(c); recursive = true, force = true)
        mkpath(rawpath(c))
    end
    return nothing
end

@inline function Base.mkpath(c::AbstractCase)::Nothing
    for pathfunc in (path, configpath, rawpath, vtppath)
        if !isdir(pathfunc(c))
            mkpath(pathfunc(c))
        end
    end
    return nothing
end

@inline function Base.rm(c::AbstractCase)::Nothing
    if isdir(path(c))
        rm(path(c); recursive = true, force = true)
    end
end

@inline function Base.fetch(c::AbstractCase)::Nothing
    if isempty(tasks(c))
        return nothing
    else
        @inbounds Base.fetch(tasks(c)[end])
        return nothing
    end
end

@inline function Base.wait(c::AbstractCase)::Nothing
    Base.fetch(c)
    return nothing
end

@inline function Base.push!(c::AbstractCase, filename::String)::Nothing
    push!(rawfilenames(c), filename)
    return nothing
end

@inline function Base.push!(c::AbstractCase, task::Base.Task)::Nothing
    push!(tasks(c), task)
    return nothing
end

@inline function save!(
    c::AbstractCase,
    e::E2ElemsCPU,
    appendix;
    format = "yyyy-mm-dd HH:MM:SS",
    compressor = kCompressor,
    alive_index::Integer = 1,
)::Nothing
    filename = rawfilename(c, appendix["WriteStep"])
    file = JLD2.jldopen(filename, "w"; compress = compressor)
    appendix["TimeStamp"] = Dates.format(Dates.now(), format)
    for (key, value) in appendix
        write(file, "appendix/$key", value)
    end
    task = Threads.@spawn begin
        @inbounds mask = @views 1:size(datai(e), 1) .<= length(e) .&& datai(e)[:, 1] .== alive_index
        @inbounds write(file, "raw/int", datai(e)[mask, :])
        @inbounds write(file, "raw/float", dataf(e)[mask, :])
        close(file)
    end
    push!(c, filename)
    push!(c, task)
    return nothing
end

@inline function read!(c::AbstractCase)::Nothing
    raw_path = rawpath(c)
    if isdir(raw_path)
        filename_list = readdir(raw_path)
        resize!(rawfilenames(c), length(filename_list))
        for (i, filename) in enumerate(filename_list)
            @inbounds rawfilenames(c)[i] = joinpath(raw_path, filename)
        end
        return nothing
    else
        resize!(rawfilenames(c), 0)
        return nothing
    end
end

@inline function Base.length(c::AbstractCase)::Int
    return length(rawfilenames(c))
end

@inline function Base.getindex(c::AbstractCase, i::Integer)::String
    return rawfilenames(c)[i]
end

@inline function load!(c::AbstractCase, e::E2ElemsCPU; appendix = appendix(), step = 0, alive_index::Integer = 1)::Nothing
    filename = rawfilename(c, step)
    if isfile(filename)
        JLD2.jldopen(filename, "r") do file
            for key in keys(appendix)
                appendix[key] = file["appendix/$key"]
            end
            n = size(file["raw/int"], 1)
            mask = 1:n
            @inbounds datai(e)[mask, :] .= file["raw/int"]
            @inbounds dataf(e)[mask, :] .= file["raw/float"]
            @inbounds datai(e)[mask, alive_index] .= 1
            EtherElems.setlen!(e, n)
        end
    end
    return nothing
end

@kwdef struct Case <: AbstractCase
    path_::String = joinpath("result", "test")
    digits_::Int = 5
    raw_filenames_::Vector{String} = String[]
    tasks_::Vector{Base.Task} = Base.Task[]
end

@inline function Case(path::String)
    return Case(path_ = path)
end
