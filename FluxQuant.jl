# Example custom Dense layer using QAT
function quantize(x, bits)
	if bits > 0
		scale = 2^(bits - 1)
		q = round.(x * scale) / scale
	else
		q = x
	end
	return q
end

function binarize(x)
	return (x .>= 0)*2.0f0 .- 1.0f0
	#return sign.(x)
end

# Define custom adjoint for Zygote to bypass the non-differentiable `round` function
# using the Straight-Through Estimator (STE)
Zygote.@adjoint function quantize(x, bits)
	return quantize(x, bits), Δ -> (Δ, nothing)
end
Zygote.@adjoint function binarize(x)
	return binarize(x), Δ -> (Δ, nothing)
end

struct QuantDense{W, B, F}
	weight::W
	bias::B
	σ::F
	bits::Int
end
struct BinarizeDense{W, B, F}
	weight::W
	bias::B
	σ::F
end

function QuantDense(in::Integer, out::Integer, σ=identity; bits=1, init=:normal)
	if init==:normal
		weight = randn(Float32, out, in)
	else
		weight = Float32.(rand(-1:1, out, in))
	end
	if bits > 0
		weight[weight.>bits] .= Float32(bits)
		weight[weight.<-bits] .= -Float32(bits)
	else 
		weight[weight.>1.f0] .= 1.f0
		weight[weight.<-1.f0] .= -1.f0
	end
	if init==:normal
		bias = randn(Float32, out)
	else
		bias = Float32.(rand(-1:1, out))
	end
	QuantDense(weight, bias, σ, bits)
end
function BinarizeDense(in::Integer, out::Integer, σ=identity; init=:normal)
	if init==:normal
		weight = randn(Float32, out, in)
		bias = randn(Float32, out)
	else
		weight = Float32.(rand(-1:2:1, out, in))
		bias = Float32.(rand(-1:2:1, out))
	end
	BinarizeDense(weight, bias, σ)
end

#Flux.@functor QuantDense

function (m::QuantDense)(x)
	# Quantize weights on the fly during the forward pass
	q_weight = quantize(m.weight,m.bits) 
	q_bias = quantize(m.bias,m.bits)
	m.σ.(q_weight * x .+ q_bias)
end
function (m::BinarizeDense)(x)
	# Quantize weights on the fly during the forward pass
	q_weight = binarize(m.weight)
	q_bias = quantize(m.bias,1)
	m.σ.(q_weight * x .+ q_bias)
end
