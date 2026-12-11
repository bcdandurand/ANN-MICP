using ChainRulesCore
actfncs = Dict()
q_actfncs = Dict()


#Binarised activations
function signact_q(val)
	return val >= 0 ? 1.f0 : -1.f0
	#return sign(val)
end
q_actfncs[0,0] = signact_q
struct signactste end
(::signactste)(val) = signact_q.(val)
# Backward pass: pass gradient straight through the rounding step, directly into tanh
function ChainRulesCore.rrule(::signactste, x)
    y = signact_q.(x)
    
    function signact_pullback(Δy)
	dsign = Float32.(abs.(x) .<= 1)
        #dsign = (abs.(x) .<= 4)*0.25f0
        ##dsign = (abs.(x) .<= 8)*0.125f0
        # Chain rule: incoming gradient * derivative of tanh
        return NoTangent(), Δy .* dsign
    end
    
    return y, signact_pullback
end
const signact = signactste()
actfncs[0,0]=signact

function tanhact1(val)
	return tanh(val)
end
function tanhact2(val)
	return tanh(2*val)
end
function tanhact4(val)
	return tanh(4*val)
end
function tanhact8(val)
	return tanh(8*val)
end
function tanhact16(val)
	return tanh(16*val)
end
q_actfncs[1,0]=actfncs[1,0]=tanhact1
q_actfncs[2,0]=actfncs[2,0]=tanhact2
q_actfncs[4,0]=actfncs[4,0]=tanhact4
q_actfncs[8,0]=actfncs[8,0]=tanhact8
q_actfncs[16,0]=actfncs[16,0]=tanhact16
