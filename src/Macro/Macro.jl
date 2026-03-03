#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-25 20:42:28
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

module Macro

macro i()
    return esc(:(idx))
end

macro j()
    return esc(:(jdx))
end

macro ni()
    return esc(:(ndx))
end

macro idata()
    return esc(:(iElems))
end

macro fdata()
    return esc(:(fElems))
end

macro with_alive(nt, expr)
    return esc(:(@inbounds if iElems[idx, getfield($nt, :alive)] == 1
        $expr
    end))
end

macro with_neighbors(nt, expr)
    return esc(:(ndx = 1;
    @inbounds while ndx <= iElems[idx, getfield($nt, :ncount)]
        @inbounds jdx = iElems[idx, getfield($nt, :nindex) + ndx - 1]
        $expr
        ndx += 1
    end))
end

export @with_alive, @with_neighbors

@inline function registerindex(s::String, nt::String)
    return Meta.parse("""
    macro $s()
        return esc(:(getfield($nt, :$s)))
    end
    """)
end

@inline function registerint(s::String, nt::String; data::String = "iElems")
    return Meta.parse("""
    macro $s(i)
        return esc(:($data[\$i, getfield($nt, :$s)]))
    end
    """)
end

@inline function registerfloat(s::String, nt::String; data::String = "fElems")
    return Meta.parse("""
    macro $s(i)
        return esc(:($data[\$i, getfield($nt, :$s)]))
    end
    """)
end

export registerindex, registerint, registerfloat

end # module Macro
