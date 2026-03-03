#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-27 22:16:59
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

@inline function configdict(; dicttype = OrderedDict)
    return dicttype(
        "info" => dicttype(
            "name" => "case",
            "date" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS"),
            "author" => "BabelSPH.jl",
            "url" => "https://github.com/kNightFloat/BabelSPH.jl",
        ),
        "domain" => dicttype("gap" => 0.1f0, "x1" => [0.0f0, 0.0f0, 0.0f0], "x2" => [1.0f0, 1.0f0, 1.0f0]),
        "particle" => [
            dicttype(
                "n" => 10,
                "expand" => "x->x",
                "int" => dicttype("alive" => 1, "tag" => 1, "movable" => 1, "cellindex" => 1, "ncount" => 1, "nindex" => 50),
                "float" => dicttype("x" => 3, "m" => 1, "u" => 3, "du" => 3, "rho" => 1, "drho" => 1, "p" => 1, "dr" => 1, "h" => 1),
            ),
        ],
        "parameter" => dicttype(),
    )
end

@inline function save(c::AbstractCase, config_dict::AbstractDict)::Nothing
    open(joinpath(configpath(c), "config.json"), "w") do io
        JSON.print(io, config_dict, 2)
    end
    return nothing
end

@inline function configdict(c::AbstractCase; dicttype = OrderedDict)::AbstractDict
    return JSON.parsefile(joinpath(configpath(c), "config.json"); dicttype = dicttype)
end
