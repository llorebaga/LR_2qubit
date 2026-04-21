using LinearAlgebra
using Random
using Printf
get(ENV, "GKSwstype", "") == "" && (ENV["GKSwstype"] = "100")
using Plots
using Plots.PlotMeasures
using LaTeXStrings

# ============================================================================
# Perfect entanglers in determinantal coordinates
#
# Reduced Weyl chamber:
#   0 <= c3 <= c2 <= c1 <= pi/2
#
# Plotting coordinates:
#   x = d1(U)^2
#   y = d2(U)^2
#
# The perfect-entangler region inside the reduced chamber is characterized by
#   c1 + c2 >= pi/2,    c2 + c3 <= pi/2.
# 
# ============================================================================

const HALF_PI = 0.5 * pi
const QUARTER_PI = 0.25 * pi
const CHAMBER_RANDOM_SAMPLES = 130_000
const PE_RANDOM_SAMPLES = 70_000
const BOUNDARY_RANDOM_SAMPLES = 4_000
const CURVE_POINTS = 801
const PE_TOL = 1.0e-12
const X_BREAK = 2.0 - sqrt(2.0)
const X_LIMITS = (-0.10, 3.10)
const Y_LIMITS = (-0.08, 2.08)

struct PEDatum
    c1::Float64
    c2::Float64
    c3::Float64
    d2sq::Float64
    d1sq::Float64
end

# Determinantal coordinates for a Weyl point (c1, c2, c3).
d2_squared(c2::Float64, c3::Float64) = 2.0 * (1.0 - cos(c2) * cos(c3))

function d1_squared(c1::Float64, c2::Float64, c3::Float64)
    cos_c1 = cos(c1)
    cos_c2 = cos(c2)
    cos_c3 = cos(c3)
    return 3.0 - cos_c1 * cos_c2 - cos_c1 * cos_c3 - cos_c2 * cos_c3
end

make_datum(c1::Float64, c2::Float64, c3::Float64) = PEDatum(
    c1,
    c2,
    c3,
    d2_squared(c2, c3),
    d1_squared(c1, c2, c3),
)

upper_curve(d2sq::Float64) = 2.0 + 0.5 * d2sq
lower_branch_low_x(d2sq::Float64) = 2.0 + 0.5 * d2sq - 0.25 * (4.0 - d2sq) * sqrt(max(d2sq * (4.0 - d2sq), 0.0))
lower_branch_mid_x(d2sq::Float64) = d2sq + 0.5
lower_branch_high_x(d2sq::Float64) = d2sq + 0.5 + 0.5 * sqrt(max((d2sq - 1.0) * (3.0 - d2sq), 0.0))

function pe_lower_boundary(d2sq::Float64)
    # The lower envelope is piecewise because three distinct boundary families
    # become active in different d2^2 ranges.
    d2sq_clamped = clamp(d2sq, 0.0, 2.0)
    if d2sq_clamped <= X_BREAK + PE_TOL
        return lower_branch_low_x(d2sq_clamped)
    elseif d2sq_clamped <= 1.0 + PE_TOL
        return lower_branch_mid_x(d2sq_clamped)
    else
        return lower_branch_high_x(d2sq_clamped)
    end
end

x_values(points::AbstractVector{PEDatum}) = [point.d1sq for point in points]
y_values(points::AbstractVector{PEDatum}) = [point.d2sq for point in points]

function random_weyl_coordinates(rng::AbstractRNG)
    coordinates = sort(rand(rng, 3) .* HALF_PI; rev=true)
    return coordinates[1], coordinates[2], coordinates[3]
end

function is_perfect_entangler(c1::Float64, c2::Float64, c3::Float64; tol::Float64=PE_TOL)
    return c3 >= -tol &&
           c2 >= c3 - tol &&
           c1 >= c2 - tol &&
           c1 <= HALF_PI + tol &&
           c1 + c2 >= HALF_PI - tol &&
           c2 + c3 <= HALF_PI + tol
end

function sample_points(num_samples::Int, rng::AbstractRNG, coordinate_sampler)
    points = PEDatum[]
    sizehint!(points, num_samples)

    for _ in 1:num_samples
        c1, c2, c3 = coordinate_sampler(rng)
        push!(points, make_datum(c1, c2, c3))
    end

    return points
end

function sample_filtered_points(num_samples::Int, rng::AbstractRNG, coordinate_sampler, accept)
    points = PEDatum[]
    sizehint!(points, num_samples)

    while length(points) < num_samples
        c1, c2, c3 = coordinate_sampler(rng)
        accept(c1, c2, c3) || continue
        push!(points, make_datum(c1, c2, c3))
    end

    return points
end

sample_random_reduced_weyl_chamber(num_samples::Int, rng::AbstractRNG) =
    sample_points(num_samples, rng, random_weyl_coordinates)

sample_random_perfect_entanglers(num_samples::Int, rng::AbstractRNG) =
    sample_filtered_points(num_samples, rng, random_weyl_coordinates, is_perfect_entangler)

function sample_random_upper_boundary_family(num_samples::Int, rng::AbstractRNG)
    return sample_points(num_samples, rng, local_rng -> begin
        c2, c3 = sort(rand(local_rng, 2) .* HALF_PI; rev=true)
        if c2 + c3 <= HALF_PI
            return HALF_PI, c2, c3
        end

        theta = rand(local_rng) * HALF_PI
        return HALF_PI, theta, HALF_PI - theta
    end)
end

sample_random_low_x_family(num_samples::Int, rng::AbstractRNG) =
    sample_points(num_samples, rng, local_rng -> begin
        theta = rand(local_rng) * QUARTER_PI
        return HALF_PI - theta, theta, 0.0
    end)

sample_random_mid_x_family(num_samples::Int, rng::AbstractRNG) =
    sample_points(num_samples, rng, local_rng -> begin
        c3 = rand(local_rng) * QUARTER_PI
        return QUARTER_PI, QUARTER_PI, c3
    end)

sample_random_high_x_family(num_samples::Int, rng::AbstractRNG) =
    sample_points(num_samples, rng, local_rng -> begin
        theta = QUARTER_PI + rand(local_rng) * QUARTER_PI
        return theta, theta, HALF_PI - theta
    end)

function configure_plotting!()
    gr(dpi=300)
    default(
        size=(980, 720),
        framestyle=:box,
        legend=:outertopright,
        linewidth=2.6,
        gridalpha=0.16,
        guidefontsize=13,
        tickfontsize=10,
        legendfontsize=10,
        markerstrokewidth=0.0,
        background_color=:white,
        foreground_color_subplot=:black,
        left_margin=14mm,
        bottom_margin=10mm,
        right_margin=6mm,
        top_margin=4mm,
    )
end

function add_gate_marker!(
    figure,
    point::PEDatum;
    label::String,
    color,
    marker,
    markersize::Real,
    strokecolor,
    strokewidth::Real,
)
    scatter!(
        figure,
        [point.d1sq],
        [point.d2sq];
        color=color,
        marker=marker,
        markersize=markersize,
        markerstrokecolor=strokecolor,
        markerstrokewidth=strokewidth,
        label=label,
    )
end

function make_main_figure(
    chamber_points::Vector{PEDatum},
    pe_points::Vector{PEDatum},
    identity_gate::PEDatum,
    cnot_gate::PEDatum,
    iswap_gate::PEDatum,
    swap_gate::PEDatum,
)
    curve_d2 = collect(range(0.0, 2.0, length=CURVE_POINTS))

    figure = scatter(
        x_values(chamber_points),
        y_values(chamber_points);
        color=RGB(0.10, 0.29, 0.43),
        alpha=0.08,
        markersize=1.8,
        label="Full chamber",
        xlabel=L"d_1^2",
        ylabel=L"d_2^2",
        xlims=X_LIMITS,
        ylims=Y_LIMITS,
    )

    scatter!(
        figure,
        x_values(pe_points),
        y_values(pe_points);
        color=RGB(0.87, 0.39, 0.17),
        alpha=0.26,
        markersize=2.4,
        label="Perfect entangler",
    )

    plot!(figure, pe_lower_boundary.(curve_d2), curve_d2; color=:darkgreen, lw=3.0, label="")
    plot!(figure, upper_curve.(curve_d2), curve_d2; color=:firebrick, lw=3.0, label="")

    add_gate_marker!(
        figure,
        identity_gate;
        label="Identity",
        color=:white,
        marker=:circle,
        markersize=9,
        strokecolor=:black,
        strokewidth=1.2,
    )
    add_gate_marker!(
        figure,
        cnot_gate;
        label="CNOT",
        color=RGB(0.10, 0.29, 0.85),
        marker=:diamond,
        markersize=10,
        strokecolor=:white,
        strokewidth=0.9,
    )
    add_gate_marker!(
        figure,
        swap_gate;
        label="SWAP",
        color=:gold,
        marker=:hexagon,
        markersize=12,
        strokecolor=:black,
        strokewidth=1.2,
    )
    add_gate_marker!(
        figure,
        iswap_gate;
        label="iSWAP",
        color=:red,
        marker=:rect,
        markersize=7,
        strokecolor=:white,
        strokewidth=0.9,
    )

    return figure
end

function print_point(label::String, point::PEDatum)
    @printf(
        "  %s: (c1, c2, c3) = (%.8f, %.8f, %.8f), (d1^2, d2^2) = (%.8f, %.8f)\n",
        label,
        point.c1,
        point.c2,
        point.c3,
        point.d1sq,
        point.d2sq,
    )
end

function main()
    rng = MersenneTwister(20260310)
    configure_plotting!()

    println("============================================================")
    println("Perfect entangler in determinantal coordinates")
    println("Reduced Weyl chamber: 0 <= c3 <= c2 <= c1 <= pi/2")
    println("PE constraints: c1 + c2 >= pi/2, c2 + c3 <= pi/2")
    println("============================================================")

    chamber_points = sample_random_reduced_weyl_chamber(CHAMBER_RANDOM_SAMPLES, rng)
    pe_points = sample_random_perfect_entanglers(PE_RANDOM_SAMPLES, rng)
    upper_family = sample_random_upper_boundary_family(BOUNDARY_RANDOM_SAMPLES, rng)
    low_x_family = sample_random_low_x_family(BOUNDARY_RANDOM_SAMPLES, rng)
    mid_x_family = sample_random_mid_x_family(BOUNDARY_RANDOM_SAMPLES, rng)
    high_x_family = sample_random_high_x_family(BOUNDARY_RANDOM_SAMPLES, rng)

    identity_gate = make_datum(0.0, 0.0, 0.0)
    cnot_gate = make_datum(HALF_PI, 0.0, 0.0)
    iswap_gate = make_datum(HALF_PI, HALF_PI, 0.0)
    swap_gate = make_datum(HALF_PI, HALF_PI, HALF_PI)

    lower_gaps = [point.d1sq - pe_lower_boundary(point.d2sq) for point in pe_points]
    upper_gaps = [upper_curve(point.d2sq) - point.d1sq for point in pe_points]
    upper_family_residual = norm(x_values(upper_family) .- upper_curve.(y_values(upper_family)), Inf)
    low_x_family_residual = norm(x_values(low_x_family) .- pe_lower_boundary.(y_values(low_x_family)), Inf)
    mid_x_family_residual = norm(x_values(mid_x_family) .- pe_lower_boundary.(y_values(mid_x_family)), Inf)
    high_x_family_residual = norm(x_values(high_x_family) .- pe_lower_boundary.(y_values(high_x_family)), Inf)

    @printf("Random reduced-chamber samples         : %d\n", length(chamber_points))
    @printf("Random perfect-entangler samples       : %d\n", length(pe_points))
    println()

    println("Representative gates:")
    print_point("Identity", identity_gate)
    print_point("CNOT", cnot_gate)
    print_point("iSWAP", iswap_gate)
    print_point("SWAP", swap_gate)
    println()

    println("Numerical verification on the PE region:")
    @printf("  min(d1^2 - lower(d2^2))              : %.12e\n", minimum(lower_gaps))
    @printf("  min(upper(d2^2) - d1^2)              : %.12e\n", minimum(upper_gaps))
    @printf("  max upper-family residual            : %.12e\n", upper_family_residual)
    @printf("  max low-x family residual            : %.12e\n", low_x_family_residual)
    @printf("  max mid-x family residual            : %.12e\n", mid_x_family_residual)
    @printf("  max high-x family residual           : %.12e\n", high_x_family_residual)
    println()

    main_png = joinpath(@__DIR__, "exact_perfect_entangler_main.png")

    main_figure = make_main_figure(
        chamber_points,
        pe_points,
        identity_gate,
        cnot_gate,
        iswap_gate,
        swap_gate,
    )

    savefig(main_figure, main_png)

    println("Saved figures:")
    println("  " * main_png)
end

main()
