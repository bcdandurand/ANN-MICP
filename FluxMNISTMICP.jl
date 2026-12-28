# From: https://github.com/FluxML/model-zoo/blob/master/vision/mlp_mnist/mlp_mnist.jl
# Simple multi-layer perceptron, for the MNIST hand-written digits.
# This example does not use a GPU, it's small enough not to need one.

using Flux, Zygote, MLDatasets, JLD2, Statistics, Printf, Random
include("FluxUtils.jl")

function setOptDefaultsMICP(opts=Dict())
	opts[:bits] = bits = haskey(opts,:bits) ? opts[:bits] : 1
	if bits > 0
		println("Number of quantisation bits: ",bits)
	elseif bits < 0
		println("Using binarization (W in {-1,1}.")
	else
		println("Not using any quantisation.")
	end
	opts[:nHL] = nHL = haskey(opts,:nHL) ? opts[:nHL] : (28^2,32,)
	println("Topology: ",nHL)

	opts[:nData] = nData = haskey(opts,:nData) ? opts[:nData] : 60000
	println("Number of training samples: ",nData)
	opts[:useSoftmax] = useSoftmax = haskey(opts,:useSoftmax) ? opts[:useSoftmax] : true
	println("Softmax built into model: ",useSoftmax)
	opts[:loss_fnc] = haskey(opts,:loss_fnc) ? opts[:loss_fnc] : (useSoftmax ? Flux.crossentropy : Flux.logitcrossentropy)
	opts[:useWReg] = useWReg = haskey(opts,:useWReg) ? opts[:useWReg] : false
	opts[:usebReg] = usebReg = haskey(opts,:usebReg) ? opts[:usebReg] : true
	println("Using weight regularisation: ",useWReg)
	println("Using bias regularisation: ",usebReg)

	if !haskey(opts,:act)
		opts[:act] = act = actfncs[0,0]
	else
		act = opts[:act]
	end
	if !haskey(opts,:q_act)
		opts[:q_act] = q_act = q_actfncs[0,0]
	else
		q_act = opts[:q_act] 
	end

	opts[:hingeLgap] = haskey(opts,:hingeLgap) ? opts[:hingeLgap] : 4
	opts[:lossdescr] = "hinge-"*string(opts[:hingeLgap])
	
	if haskey(opts,:filename)
		fname = opts[:filename]
		opts[:filename] = fname*".jld2"
	else
		fname = generateFilename(nHL,0,0,bits)
		fname = joinpath(folder, fname)
		opts[:filename] = fname*".jld2"
	end
	opts[:timelimit] = haskey(opts,:timelimit) ? opts[:timelimit] : 1600
	println("Using filename: ",opts[:filename])

	return opts
end

using JuMP, Gurobi 
function setupMICPModel(opts=Dict(); fluxmodel=nothing, data=nothing, M=Dict())
	setOptDefaultsMICP(opts)
	if fluxmodel==nothing
		fluxmodel = generateFullyConnectedModel(opts[:nHL]; act=opts[:q_act], bits=0, useSoftmax=opts[:useSoftmax])
	end
	M[:fluxmodel] = fluxmodel
	if data==nothing
		permdata = haskey(opts,:permdata) ? opts[:permdata] : false
		data = getMNISTData(opts; rando=permdata)
	end
	M[:data] = data
	nData = M[:nData] = opts[:nData]

	nHL = opts[:nHL]
	M[:L] = opts[:L] = L = length(nHL)
	nL = Dict()
	for l=0:(L-1)
		nL[l] = nHL[l+1]
	end
	nL[L] = 10
	opts[:nL] = M[:nL] = nL

	M[:nHO] = nHO = sum(nL[l] for l=1:L)
	M[:nH] = nH = sum(nL[l] for l=1:(L-1))
	M[:nE] = nE = sum( nL[l]*nL[l-1] for l=1:L)

	eta = Dict()
	eta[1,1],eta[1,-1] = 0,1.0/256
	for l=2:(L-1)
		eta[l,1],eta[l,-1] = 0,1
	end
	M[:eta] = opts[:eta] = eta

	M[:uu] = uu = Dict()
	M[:act] = act = Dict()
	M[:eFlows] = eFlows = Dict()

	M[:model] = model = direct_model(Gurobi.Optimizer())

	# act[0] and act[L] are to be fixed
		#act[0] = data[:train_x]
		#act[L] = 2*data[:train_y] .- 1.f0
	# act[0] and act[L] could also be initialised to fixed constants,
	#	but making them fixed variables improves solution quality for some reason
	act[0] = @variable(model, [i=1:nL[0],xi=1:nData])
	for i=1:nL[0],xi=1:nData
		fix(act[0][i,xi],data[:train_x][i,xi];force=true)
	end
	act[L] = @variable(model, [i=1:nL[L],xi=1:nData])
	for i=1:nL[L],xi=1:nData
		fix(act[L][i,xi],2*data[:train_y][i,xi] - 1.0;force=true)
	end
	# Making act[0] and act[L] variables also allows for training batches to be changed.

	M[:gapL] = gapL = opts[:hingeLgap]
	
	for lIdx=1:(L-1)
		uu[lIdx,:act] = @variable(model, [i=1:nL[lIdx],xi=1:nData], Bin)
		act[lIdx] = @expression(model, [i=1:nL[lIdx],xi=1:nData], 2*uu[lIdx,:act][i,xi] - 1)
	end
	M[:W],M[:b],M[:preact] = W,b,preact = Dict(),Dict(),Dict()
	WAbs,bAbs=Dict(),Dict()
	M[:balW] = balW=Dict()
	hingeExpr,hingeTerms=Dict(),Dict()
	M[:hingeExpr] = hingeExpr
	WRegTerms,bRegTerms=Dict(),Dict()
	M[:WMax] = opts[:WMax] = WMax = opts[:bits] > 0 ? opts[:bits] : 1
	M[:WMin] = opts[:WMin] = WMin = -WMax
	for lIdx=1:L
		W[lIdx] = @variable(model, [i=1:nL[lIdx],j=1:nL[lIdx-1]], base_name="W$lIdx")
		if haskey(opts,:balW) && opts[:balW]
			balW[lIdx] = @variable(model, [i=1:nL[lIdx]])
			for i=1:nL[lIdx]
				@constraint(model, [i=1:nL[lIdx]], balW[lIdx][i] >= sum(W[lIdx][i,:]))
				@constraint(model, [i=1:nL[lIdx]], balW[lIdx][i] >= -sum(W[lIdx][i,:]))
			end
		elseif haskey(opts,:balWEq) && opts[:balWEq]
			@constraint(model, [i=1:nL[lIdx]], sum(W[lIdx][i,:]) == 0)
		end
		b[lIdx] = @variable(model, [i=1:nL[lIdx]], base_name="b$lIdx")
		for i=1:nL[lIdx]
			set_integer(b[lIdx][i])
			#set_lower_bound(b[lIdx][i], WMin)
			#set_upper_bound(b[lIdx][i], WMax)
			for j=1:nL[lIdx-1]
				set_lower_bound(W[lIdx][i,j], WMin)
				set_upper_bound(W[lIdx][i,j], WMax)
				set_integer(W[lIdx][i,j])
			end
		end
		
		if lIdx>1 && haskey(opts,:McCormick) && opts[:McCormick]
			uu[lIdx,:preact] = @variable(model,[i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData])
			if true
				# McCormick formulation via indicators; seems to yield better solver performance
				@constraint(model, [i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData], 
					uu[lIdx-1,:act][j,xi] --> { uu[lIdx,:preact][i,j,xi] == W[lIdx][i,j] })
				@constraint(model, [i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData], 
					!uu[lIdx-1,:act][j,xi] --> { uu[lIdx,:preact][i,j,xi] == 0 })
			else
				#Direct McCormick formulation
				uu[lIdx,:preact] = @variable(model,[i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData])
				@constraint(model, [i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData],
					uu[lIdx,:preact][i,j,xi] >=  WMin*uu[lIdx-1,:act][j,xi])
				@constraint(model, [i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData],
					uu[lIdx,:preact][i,j,xi] >=  WMax*uu[lIdx-1,:act][j,xi] + W[lIdx][i,j] - WMax)
				@constraint(model, [i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData],
					uu[lIdx,:preact][i,j,xi] <=  WMax*uu[lIdx-1,:act][j,xi]) 
				@constraint(model, [i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData],
					uu[lIdx,:preact][i,j,xi] <=  WMin*uu[lIdx-1,:act][j,xi] + W[lIdx][i,j] - WMin)
			end
			preact[lIdx] = @expression(model, [i=1:nL[lIdx], xi=1:nData], 
				sum( -W[lIdx][i,j] + 2*uu[lIdx,:preact][i,j,xi] for j=1:nL[lIdx-1] ) + b[lIdx][i] )
		else
			# eFlows is not necessary in terms of modelling correctness, 
				# but its use improves the solution quality for some reason.
			eFlows[lIdx] = @variable(model, [i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData])
			@constraint(model, [i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData], eFlows[lIdx][i,j,xi] == W[lIdx][i,j]*act[lIdx-1][j,xi])
			preact[lIdx] = @expression(model, [i=1:nL[lIdx], xi=1:nData], 
				sum( eFlows[lIdx][i,j,xi] for j=1:nL[lIdx-1] ) + b[lIdx][i] )
				#sum( W[lIdx][i,j]*act[lIdx-1][j,xi] for j=1:nL[lIdx-1] ) + b[lIdx][i] )
		end
	end
	for lIdx=1:(L-1)
		@constraint(model, [i=1:nL[lIdx],xi=1:nData],  
			uu[lIdx,:act][i,xi] --> {eta[lIdx,1] <= preact[lIdx][i,xi]} )
		@constraint(model, [i=1:nL[lIdx],xi=1:nData], 
			!uu[lIdx,:act][i,xi] --> {preact[lIdx][i,xi] <= -eta[lIdx,-1]} )
	end
	M[:actconstrObj] = AffExpr(0.0)
	if haskey(opts,:actconstr) && opts[:actconstr] > 0
		for lIdx=1:(L-1)
			uu[lIdx,:actconstr] = @variable(model,[xi=1:nData])
			for xi=1:nData
				set_lower_bound(uu[lIdx,:actconstr][xi],0.0)
			end
			@constraint(model,[xi=1:nData], uu[lIdx,:actconstr][xi] >= sum(uu[lIdx,:act][:,xi]) - opts[:actconstr])
		end
		M[:actconstrObj] = @expression(model, sum( sum( uu[lIdx,:actconstr] ) for lIdx=1:(L-1)))
	elseif haskey(opts,:actconstrIneq) && opts[:actconstrIneq] > 0
		for lIdx=1:(L-1)
			@constraint(model,[xi=1:nData], sum(uu[lIdx,:act][:,xi]) <= opts[:actconstrIneq])
		end
	end

	M[:balactObj] = AffExpr(0.0)
	if haskey(opts,:balact) && opts[:balact]
		for lIdx=1:(L-1)
			uu[lIdx,:balact] = @variable(model)
			set_lower_bound(uu[lIdx,:balact],0.0)
			@constraint(model, uu[lIdx,:balact] >=  sum(uu[lIdx,:act]) )
			@constraint(model, uu[lIdx,:balact] >= -sum(uu[lIdx,:act]) )
		end
		M[:balactObj] = @expression(model, sum( uu[lIdx,:balact] for lIdx=1:(L-1)))
	end


	maxGaps=Dict()
	M[:lossH] = lossH = AffExpr(0.0)
	if haskey(opts,:gapH) && opts[:gapH] > 0
		for lIdx=1:(L-1)
			maxGaps[lIdx] = @variable(model, [i=1:nL[lIdx]])
			for i=1:nL[lIdx]
				set_lower_bound(maxGaps[lIdx][i],0.0)
			end
			@constraint(model, [i=1:nL[lIdx],xi=1:nData],  
				uu[lIdx,:act][i,xi] --> {maxGaps[lIdx][i] >= opts[:gapH] - preact[lIdx][i,xi]} )
			@constraint(model, [i=1:nL[lIdx],xi=1:nData],  
				!uu[lIdx,:act][i,xi] --> {maxGaps[lIdx][i] >= opts[:gapH] + preact[lIdx][i,xi]} )
		end
		M[:lossH] = lossH = @expression(model, sum( sum(maxGaps[lIdx]) for lIdx=1:(L-1)))
	end


	uu[:softmax] = @variable(model,[xi=1:nData])

	hingeExpr[L] = @expression(model, [i=1:nL[L],xi=1:nData], gapL - act[L][i,xi]*(preact[L][i,xi] - uu[:softmax][xi]) )
	if haskey(opts,:hybridMaxL1) && opts[:hybridMaxL1]
		maxGaps[L] = @variable(model, [i=1:nL[L]])
		for i=1:nL[L]
			set_lower_bound(maxGaps[L][i],0.0)
		end
		@constraint(model,[i=1:nL[L],xi=1:nData], maxGaps[L][i] >= hingeExpr[L][i,xi])
	end

	hingeTerms[L] = @variable(model, [i=1:nL[L],xi=1:nData], base_name="hingeTermsL")
	for i=1:nL[L],xi=1:nData
		set_lower_bound(hingeTerms[L][i,xi],0.0)
	end

	if haskey(opts,:hybridMaxL1) && opts[:hybridMaxL1]
		@constraint(model,[i=1:nL[L],xi=1:nData], hingeTerms[L][i,xi] >= hingeExpr[L][i,xi])
	else
		@constraint(model,[i=1:nL[L],xi=1:nData], 3*hingeTerms[L][i,xi] >= hingeExpr[L][i,xi])
		@constraint(model,[i=1:nL[L],xi=1:nData], 3*hingeTerms[L][i,xi] >= 3*hingeExpr[L][i,xi] - 2*gapL)
	end

	M[:WProx] = WProx = AffExpr(0.0)
	if haskey(opts,:proxpt) && opts[:proxpt] > 0
		M[:WCtr] = WCtr = Dict()
		for lIdx=1:L
			WCtr[lIdx] = @variable(model,[i=1:nL[lIdx],j=1:nL[lIdx-1]], base_name="WCtr$lIdx") #To be fixed
			uu[lIdx,:WCtr] = @variable(model,[i=1:nL[lIdx],j=1:nL[lIdx-1]], base_name="auxWCtr$lIdx") #Aux to define prox terms
			for i=1:nL[lIdx],j=1:nL[lIdx-1]
				set_lower_bound(uu[lIdx,:WCtr][i,j],0.0)
			end
			@constraint(model, [i=1:nL[lIdx],j=1:nL[lIdx-1]], uu[lIdx,:WCtr][i,j] >=  W[lIdx][i,j] - WCtr[lIdx][i,j] ) 
			@constraint(model, [i=1:nL[lIdx],j=1:nL[lIdx-1]], uu[lIdx,:WCtr][i,j] >= -W[lIdx][i,j] + WCtr[lIdx][i,j] ) 
		end
		M[:WProx] = WProx = @expression(model, sum( sum(uu[lIdx,:WCtr]) for lIdx=1:L ) )
	end

	M[:WReg] = WReg = AffExpr(0.0)
	if haskey(opts,:WDensity)
		M[:WReg] = WReg = @variable(model, base_name="WReg")
		set_lower_bound(WReg,0)
		for lIdx=1:L
			uu[lIdx,:W] = @variable(model,[i=1:nL[lIdx],j=1:nL[lIdx-1]])
			@constraint(model,[i=1:nL[lIdx],j=1:nL[lIdx-1]], uu[lIdx,:W][i,j] >= -W[lIdx][i,j])
			@constraint(model,[i=1:nL[lIdx],j=1:nL[lIdx-1]], uu[lIdx,:W][i,j] >=  W[lIdx][i,j])
		end
		@constraint(model, WReg >= sum( sum(uu[lIdx,:W]) for lIdx=1:L) - round(opts[:WDensity]*nE) )
		#M[:WReg] = WReg = @expression(model, sum( sum(uu[lIdx,:W]) for lIdx=1:L) )
		
	end
	M[:bReg] = bReg = AffExpr(0.0)
	if haskey(opts,:usebReg) && opts[:usebReg]
		for lIdx=1:L
			uu[lIdx,:b] = @variable(model,[i=1:nL[lIdx]], base_name="auxbReg$lIdx")
			for i=1:nL[lIdx]
				set_lower_bound(uu[lIdx,:b][i],0)
			end
			@constraint(model,[i=1:nL[lIdx]], uu[lIdx,:b][i] >= -b[lIdx][i]-1)
			@constraint(model,[i=1:nL[lIdx]], uu[lIdx,:b][i] >= b[lIdx][i]-1)
		end
		M[:bReg] = bReg = @expression(model, sum( sum(uu[lIdx,:b]) for lIdx=1:L ) )
	end
	#Enforcing tendency for b values to be balanced within layers (roughly summing to 0)
	M[:balb] = balb = AffExpr(0.0)
	if haskey(opts,:balb) && opts[:balb]
		for lIdx=1:(L-1)
			uu[lIdx,:balb] = @variable(model, base_name="auxbalb$lIdx")
			#@constraint(model, uu[lIdx,:balb] >= -(sum(b[lIdx])+round(nL[lIdx]/2)))
			#@constraint(model, uu[lIdx,:balb] >=   sum(b[lIdx])+round(nL[lIdx]/2) )
			@constraint(model, uu[lIdx,:balb] >= -sum(b[lIdx]) )
			@constraint(model, uu[lIdx,:balb] >=  sum(b[lIdx]) )
		end
		M[:balb] = balb = @expression(model, sum( uu[lIdx,:balb] for lIdx=1:(L-1) ) )
	elseif haskey(opts,:balbEq) && opts[:balbEq]
		for lIdx=1:(L-1)
			@constraint(model, sum(b[lIdx]) == 0)
		end
	end

	if haskey(opts,:hybridMaxL1) && opts[:hybridMaxL1]
		M[:loss] = loss = @expression(model, 0.5*sum(hingeTerms[L]) + 0.5*sqrt(nData)*sum(maxGaps[L]) )
	else
		M[:loss] = loss = @expression(model, sum(hingeTerms[L]))
	end
	gapHWeight = 1.0/nH
	if haskey(opts,:gapHParam)
		gapHWeight *= opts[:gapHParam]
	end
	M[:balWObj] = balWObj = AffExpr(0.0)
	if haskey(opts,:balW) && opts[:balW]
		M[:balWObj] = balWObj = @expression(model, sum( sum(balW[l]) for l=1:L) )
	end
	ObjExpr = @expression(model, (1.0/nData)*loss + 1.0/(nData*nHO)*bReg + (1.0/nE)*WReg 
		+ (1.0/nE)*WProx + gapHWeight*lossH + (1.0/(nData*nHO))*balWObj + 1.0/(nData*nH)*balb
		+ (1.0/nData)*M[:actconstrObj] + (1.0/(nData*nH))*M[:balactObj] )
	@objective(model,Min, ObjExpr)
	return M
end
function fixAllWb(M)
	fixLayerWb(M)
end
function fixLayerWb(M; useLayers=1:M[:L])
	model=M[:model]
	fluxmodel=M[:fluxmodel]
	L=M[:L]
	W=M[:W]
	b=M[:b]
	nL=M[:nL]
	for l=useLayers
		WVal = Flux.trainable(fluxmodel).layers[l].weight
		bVal = Flux.trainable(fluxmodel).layers[l].bias
		for i=1:nL[l]
			for j=1:nL[l-1]
				fix(W[l][i,j],WVal[i,j];force=true)
			end
			fix(b[l][i],bVal[i];force=true)
		end
	end
end
function fixWbIdx(M; fixIdx=Dict())
	model=M[:model]
	fluxmodel=M[:fluxmodel]
	W=M[:W]
	b=M[:b]
	for l=keys(fixIdx)
		WVal = Flux.trainable(fluxmodel).layers[l].weight
		bVal = Flux.trainable(fluxmodel).layers[l].bias
		for i=fixIdx[l][1]
			for j=fixIdx[l][2]
				fix(W[l][i,j],WVal[i,j];force=true)
			end
			fix(b[l][i],bVal[i];force=true)
		end
	end
end
function unfixAllWb(M)
	unfixLayerWb(M)
end
function unfixLayerWb(M; useLayers=1:M[:L])
	model=M[:model]
	WMax,WMin=M[:WMax],M[:WMin]
	L=M[:L]
	W=M[:W]
	b=M[:b]
	nL=M[:nL]
	for l=useLayers
		for i=1:nL[l]
			for j=1:nL[l-1]
				unfix(W[l][i,j])
				set_integer(W[l][i,j])
				set_lower_bound(W[l][i,j],WMin)
				set_upper_bound(W[l][i,j],WMax)
			end
			unfix(b[l][i])
			set_integer(b[l][i])
		end
	end
	return
end
function unfixWbIdx(M; unfixIdx=Dict())
	model=M[:model]
	WMax,WMin=M[:WMax],M[:WMin]
	W=M[:W]
	b=M[:b]
	for l=keys(unfixIdx)
		for i=unfixIdx[l][1]
			for j=unfixIdx[l][2]
				unfix(W[l][i,j])
				set_integer(W[l][i,j])
				set_lower_bound(W[l][i,j],WMin)
				set_upper_bound(W[l][i,j],WMax)
			end
			unfix(b[l][i])
			set_integer(b[l][i])
		end
	end
end
function solveMICPAiO(M,opts; soln=Dict() )
	model = soln[:model] = M[:model]
	fluxmodel = soln[:fluxmodel] = M[:fluxmodel]
	data = M[:data]
	L=M[:L]
	W=M[:W]
	b=M[:b]

	println("opts: ",opts)
	set_attribute(model, "TimeLimit", opts[:timelimit])
	set_attribute(model, "Threads", 0)
	if opts[:alg] == "NoRel"
		set_attribute(model, "NoRelHeurTime",opts[:timelimit])
	end
	#set_attribute(model, "Method", 2)
	if false
		set_silent(model)
	end
	optimize!(model)
	println("Termination status: ",termination_status(model))
	println("Primal status: ",primal_status(model))
	if primal_status(model) != MOI.NO_SOLUTION
		soln[:WModel],soln[:bModel]=Dict(),Dict()
		soln[:aaVal]=Dict()
		soln[:actVal]=Dict()
		soln[:preact]=Dict()
		soln[:actVal][0] = value.(M[:act][0])
		soln[:actVal][L] = value.(M[:act][L])
		for lIdx=1:L
			WVal = Flux.trainable(fluxmodel).layers[lIdx].weight
			soln[:WModel][lIdx] = Float32.(round.(value.(W[lIdx])))
			WVal[:,:] = soln[:WModel][lIdx][:,:]
			bVal = Flux.trainable(fluxmodel).layers[lIdx].bias
			soln[:bModel][lIdx] = Float32.(round.(value.(b[lIdx])))
			bVal[:] = soln[:bModel][lIdx][:]
		end
		fixLayerWb(M; useLayers=1:(L-1))
		set_attribute(model,"TimeLimit",60)
		optimize!(model)
		WDensity,bDensity=0.0,0.0
		soln[:lossval] = value(M[:loss])
		if haskey(opts,:gapH) && opts[:gapH] > 0
			soln[:lossHval] = value(M[:lossH])
			soln[:lossHobj] = value(M[:lossH])/M[:nH]
			if haskey(opts,:gapHParam)
				soln[:lossHobj] *= opts[:gapHParam]
			end
		end
		for lIdx=1:L
			WVal = Flux.trainable(fluxmodel).layers[lIdx].weight
			soln[:WModel][lIdx] = Float32.(round.(value.(W[lIdx])))
			WVal[:,:] = soln[:WModel][lIdx][:,:]
			bVal = Flux.trainable(fluxmodel).layers[lIdx].bias
			soln[:bModel][lIdx] = Float32.(round.(value.(b[lIdx])))
			bVal[:] = soln[:bModel][lIdx][:]
			if lIdx < L
				soln[:aaVal][lIdx] = round.(value.(M[:uu][lIdx,:act]))
				soln[:actVal][lIdx] = round.(value.(M[:act][lIdx]))
			end
			soln[:preact][lIdx] = value.(M[:preact][lIdx])
			
			println("Average |W[",lIdx,"]| saturation: ",
				mean(abs.(WVal)), " with std: ",std(abs.(WVal)))
			println("Average |b[",lIdx,"]| saturation: ",
				mean(abs.(bVal)), " with std: ",std(abs.(bVal)), " with maxabs: ",maximum(abs.(bVal)) )
		
			WDensity += sum(abs.(WVal))
			bDensity += sum(abs.(bVal))
		end
		WDensity /= M[:nE]
		bDensity /= M[:nHO]
		soln[:opt] = objective_value(model)
		soln[:optbd] = objective_bound(model)
		println("|W| average ",round(100*WDensity;digits=2), "    |b| average ", round(100*bDensity;digits=2) )
		print("Optimal value | bound: ",round(soln[:opt];digits=2),
			" | ",round(soln[:optbd];digits=2))
		print("    Loss value: ",round(soln[:lossval]/M[:nData];digits=4))
		if haskey(opts,:gapH) && opts[:gapH] > 0
			print("    LossH value: ",round(soln[:lossHobj];digits=4))
		end
		println("    Solve time: ",round(solve_time(model);digits=1))
		evaluateModel(fluxmodel,opts,data,soln; updateBest=false)
		unfixLayerWb(M; useLayers=1:(L-1))
	else
		println("No solution found.")
	end
	set_attribute(model, "TimeLimit", 7200)
	return soln
end
function crossLayerDecomp(M,opts)
	model=M[:model]
	L=M[:L]
	nL=M[:nL]
	blockIdx=1
	bcdDecomp,bcdBnB = Dict(),Dict()
	if !haskey(opts,:bcdopts)
		opts[:bcdopts]=Dict()
	end
	if !haskey(opts[:bcdopts],:X)
		opts[:bcdopts][:X]=true
	end
	if !haskey(opts[:bcdopts],:fH)
		opts[:bcdopts][:fH]=true
	end
	if !haskey(opts[:bcdopts],:bH)
		opts[:bcdopts][:bH]=false
	end
	#Cross-layer blocks
	if opts[:bcdopts][:X]
		for l=(L-1):-1:1
			bcdDecomp[blockIdx] = Dict()
			bcdDecomp[blockIdx][l+1]=(1:nL[l+1],1:2:nL[l])
			bcdDecomp[blockIdx][l]=(2:2:nL[l],1:nL[l-1])
			bcdBnB[blockIdx]=false
			blockIdx += 1
		end
		for l=(L-1):-1:1
			bcdDecomp[blockIdx] = Dict()
			bcdDecomp[blockIdx][l+1]=(1:nL[l+1],2:2:nL[l])
			bcdDecomp[blockIdx][l]=(1:2:nL[l],1:nL[l-1])
			bcdBnB[blockIdx]=false
			blockIdx += 1
		end
	end
	#Layer blocks
	if opts[:bcdopts][:fH]
		for l=1:L
			bcdDecomp[blockIdx] = Dict()
			bcdDecomp[blockIdx][l]=(1:nL[l],1:nL[l-1])
			bcdBnB[blockIdx] = l==L ? true : false
			blockIdx += 1
		end
	end
	if opts[:bcdopts][:bH]
		for l=L:-1:1
			bcdDecomp[blockIdx] = Dict()
			bcdDecomp[blockIdx][l]=(1:nL[l],1:nL[l-1])
			bcdBnB[blockIdx] = l==L ? true : false
			blockIdx += 1
		end
	end
	return bcdDecomp,bcdBnB
end
function evaluateModel(fluxmodel,opts,data,soln; updateBest=true)
	soln[:q_train_acc1],soln[:q_train_acc2],soln[:q_loss] = simple_accuracy(fluxmodel,data[:train_x],data[:train_y],opts[:useSoftmax],opts[:loss_fnc])
	soln[:q_trainfull_acc1],soln[:q_trainfull_acc2],soln[:q_lossfull] = simple_accuracy(fluxmodel,data[:train_x_full],data[:train_y_full],opts[:useSoftmax],opts[:loss_fnc])
	soln[:q_test_acc1],soln[:q_test_acc2],_ = simple_accuracy(fluxmodel,data[:test_x],data[:test_y],opts[:useSoftmax],opts[:loss_fnc])
	@printf("Accuracy (weak|strong) Training: (%6.2f | %6.2f)    Full Training: (%6.2f | %6.2f)    Testing: (%6.2f | %6.2f)\n",
		soln[:q_train_acc1],soln[:q_train_acc2],
		soln[:q_trainfull_acc1],soln[:q_trainfull_acc2],
		soln[:q_test_acc1],soln[:q_test_acc2])
	@printf("CE Loss (training | full): (%.2e | %.2e)\n", soln[:q_loss], soln[:q_lossfull])
	flush(stdout)
	if updateBest && soln[:best_test_acc] < soln[:q_test_acc1]
		soln[:best_test_acc] = soln[:q_test_acc1]
		for l=1:opts[:L]
			soln[:WBest][l][:,:] = soln[:WModel][l][:,:]
			soln[:bBest][l][:] = soln[:bModel][l][:]
		end
	end
end
function solveMICPBCD(M,opts; soln=Dict() )
	model = soln[:model] = M[:model]
	fluxmodel = soln[:fluxmodel] = M[:fluxmodel]
	data = M[:data]
	nL=M[:nL]
	L=M[:L]
	W=M[:W]
	b=M[:b]
	WMin,WMax=M[:WMin],M[:WMax]
	nsteps = 20
	soln[:WModel],soln[:bModel]=Dict(),Dict()
	soln[:WBest],soln[:bBest]=Dict(),Dict()
	soln[:aaVal]=Dict()
	println("opts: ",opts)
	#Initialise to random ints
	for lIdx=1:L
		WVal = Flux.trainable(fluxmodel).layers[lIdx].weight
		soln[:WBest][lIdx] = Float32.(rand(WMin:WMax, size(WVal)...))
		soln[:WModel][lIdx] = soln[:WBest][lIdx][:,:]
		WVal[:,:] = soln[:WBest][lIdx]
		bVal = Flux.trainable(fluxmodel).layers[lIdx].bias
		soln[:bBest][lIdx] = zeros(Float32,size(bVal)...)
		soln[:bModel][lIdx] = soln[:bBest][lIdx][:]
		bVal[:] .= 0.f0
	end
	if haskey(opts,:proxpt) && opts[:proxpt] > 0
		for lIdx=1:L
			for i=1:nL[lIdx],j=1:nL[lIdx-1]
				fix(M[:WCtr][lIdx][i,j],0.0;force=true)
			end
		end
	end
	# Printing state of initial model
	evaluateModel(fluxmodel,opts,data,soln; updateBest=false)
	soln[:best_test_acc] = soln[:q_test_acc2]
	soln[:lossHval] = 0.0
	soln[:lossHobj] = 0.0
	prev_opt = 1.0e6


	fixLayerWb(M)
	timeLimitSP = Int(60*round(opts[:nData]/100))
	totalSolveTime = 0
	set_attribute(model, "Threads", 0)
	set_attribute(model, "TimeLimit", timeLimitSP)
	set_attribute(model, "NoRelHeurTime",timeLimitSP)
	set_attribute(model, "SolutionLimit",100)
	set_silent(model)
	bcdDecomp,bcdBnB = crossLayerDecomp(M,opts)
	for n=1:nsteps
		prev_opt_step = prev_opt
		println("\n\nBCD step $n.")
		for clblk=1:length(bcdDecomp)
			println("\nBlock active indices: ",bcdDecomp[clblk])
			unfixWbIdx(M; unfixIdx=bcdDecomp[clblk])
			if bcdBnB[clblk]
				set_attribute(model, "NoRelHeurTime",0.0)
			else
				set_attribute(model, "NoRelHeurTime",timeLimitSP)
			end
			totalSolveTime += @elapsed optimize!(model)
			if primal_status(model) != MOI.NO_SOLUTION
				soln[:opt] = objective_value(model)
				soln[:optbd] = objective_bound(model)
				soln[:lossval] = value(M[:loss])
				if haskey(opts,:gapH) && opts[:gapH] > 0
					soln[:lossHval] = value(M[:lossH])
					soln[:lossHobj] = value(M[:lossH])/M[:nH]
					if haskey(opts,:gapHParam)
						soln[:lossHobj] *= opts[:gapHParam]
					end
				end
				if soln[:opt] < prev_opt
					for l=keys(bcdDecomp[clblk])
						(ii,jj)=bcdDecomp[clblk][l]
						WVal = Flux.trainable(fluxmodel).layers[l].weight
						soln[:WModel][l][ii,jj] = Float32.(round.(value.(W[l])))[ii,jj]
						WVal[ii,jj] = soln[:WModel][l][ii,jj]
	
						bVal = Flux.trainable(fluxmodel).layers[l].bias
						soln[:bModel][l][ii] = Float32.(round.(value.(b[l])))[ii]
						bVal[ii] = soln[:bModel][l][ii]

					end
					print("Optimal value | bound: ",round(objective_value(model);digits=2),
						" | ",round(objective_bound(model);digits=2))
					print("    Loss value: ",round(soln[:lossval]/M[:nData];digits=4))
					if haskey(opts,:gapH) && opts[:gapH] > 0
						print("    LossH value: ",round(soln[:lossHobj];digits=4))
					end
					println("    Solve time: ",round(solve_time(model);digits=1),
						"    Total solve time: ",round(totalSolveTime;digits=1))
					evaluateModel(fluxmodel,opts,data,soln)
					prev_opt = soln[:opt]
				else
					println("Block update failed to improve the optimal value.")
				end
				if haskey(opts,:proxpt) && opts[:proxpt] > 0
					for l=keys(bcdDecomp[clblk])
						(ii,jj)=bcdDecomp[clblk][l]
						for i=ii,j=jj
							fix(M[:WCtr][l][i,j],soln[:WModel][l][i,j];force=true)
						end
					end
				end
			else
				println("Block update failed.")
			end
			fixWbIdx(M; fixIdx=bcdDecomp[clblk])
			if haskey(soln,:lossval) && soln[:lossval]/M[:nData] + soln[:lossHobj] < 1e-4
				break
			end
			if totalSolveTime >= 7200
				break
			end
			#End of BCD subproblem
		end
		if haskey(soln,:lossval) && soln[:lossval]/M[:nData] + soln[:lossHobj] < 1e-4
			break
		end
		if totalSolveTime >= 7200
			break
		end
		if prev_opt >= prev_opt_step
			println("Likely stationarity at partial minimum encountered; finishing BCD.")
			break
		end
		# End of BCD step
	end
	if totalSolveTime >= 7200
		println("Maximum total BCD solve time of 2 hours reached.")
	end
	if haskey(opts,:proxpt) && opts[:proxpt] > 0
		for lIdx=1:L
			for i=1:nL[lIdx],j=1:nL[lIdx-1]
				unfix(M[:WCtr][lIdx][i,j])
			end
		end
	end
	unfixLayerWb(M)
	set_attribute(model, "TimeLimit", 7200)
	set_attribute(model, "NoRelHeurTime",7200)
	set_attribute(model, "SolutionLimit",1000000)
	act=Dict()
	act[0]=value.(M[:act][0])
	for lIdx=1:(L-1)
		soln[:aaVal][lIdx] = (soln[:WModel][lIdx]*act[lIdx-1] .+ soln[:bModel][lIdx] .>= 0)
		act[lIdx] = 2*soln[:aaVal][lIdx] .- 1
	end
	WDensity,bDensity=0.0,0.0
	for lIdx=1:L
		WVal = Flux.trainable(fluxmodel).layers[lIdx].weight
		WVal[:,:] = soln[:WBest][lIdx] 
		bVal = Flux.trainable(fluxmodel).layers[lIdx].bias
		bVal[:] = soln[:bBest][lIdx] 
		println("Average |W[",lIdx,"]| saturation: ",
			mean(abs.(WVal)), " with std: ",std(abs.(WVal)))
		println("Average |b[",lIdx,"]| saturation: ",
			mean(abs.(bVal)), " with std: ",std(abs.(bVal)), " with maxabs: ",maximum(abs.(bVal)) )
		WDensity += sum(abs.(WVal))
		bDensity += sum(abs.(bVal))
	end
	WDensity /= M[:nE]
	bDensity /= M[:nHO]
	println("|W| average ",round(100*WDensity;digits=2), "    |b| average ", round(100*bDensity;digits=2) )
	println("\nFinal model evaluation:")
	if haskey(soln,:opt) && haskey(soln,:optbd)
		println("Optimal value | bound: ",round(soln[:opt];digits=2), " | ",round(soln[:optbd];digits=2))
	end
	evaluateModel(fluxmodel,opts,data,soln; updateBest=false)
	
	return soln
end

#***************
function fixAllAct(M,soln; useLayers=1:(M[:L]-1))
	model = M[:model]
	aaVal = soln[:aaVal]
	uu = M[:uu]
	L=M[:L]
	nL=M[:nL]
	nData=M[:nData]
	for l=useLayers
		for i=1:nL[l],xi=1:nData
			fix(uu[l,:act][i,xi],aaVal[l][i,xi];force=true)
		end
	end
	return
end
function unfixAllAct(M; useLayers=1:(M[:L]-1))
	model = M[:model]
	uu = M[:uu]
	L=M[:L]
	nL=M[:nL]
	nData=M[:nData]
	for l=useLayers
		for i=1:nL[l],xi=1:nData
			unfix(uu[l,:act][i,xi])
			set_binary(uu[l,:act][i,xi])
		end
	end
	return
end
function polishHiddenLayerWeights(opts,soln; 
	M=nothing, data=nothing, gapN=4.0, timeLim=1800, nThreads=0, silent=false, 
	useLayers=1:(opts[:L]-1), checkAct=false )

	if M==nothing
		soln[:aaVal],soln[:WModel],soln[:bModel]=Dict(),Dict(),Dict()
		setOptDefaultsMICP(opts)
		fluxmodel=nothing
		if haskey(soln,:fluxmodel)
			fluxmodel=soln[:fluxmodel]
		end
		M = setupMICPModel(opts; fluxmodel=fluxmodel, data=data)
	end

	model = M[:model]
	nData = M[:nData]
	eta = M[:eta]
	lOut = L = M[:L]
	data = M[:data]
	gapO = M[:gapL]
	fluxmodel = M[:fluxmodel]

	nL = M[:nL]
	nH = M[:nH]
	nHO = M[:nHO]
	nE = M[:nE]

	W,b=M[:W],M[:b]
	WAbs,bAbs=Dict(),Dict()
	hingeExpr=M[:hingeExpr]
	maxGaps=Dict()

	WReg = M[:WReg]
	bReg = M[:bReg]
	
	act=Dict()
	act[0] = data[:train_x]
	for l=1:L
		WFlux = soln[:WModel][l] = soln[:fluxmodel].layers[l].weight
		bFlux = soln[:bModel][l] = soln[:fluxmodel].layers[l].bias
		if l < L
			soln[:aaVal][l] = (WFlux*act[l-1] .+ bFlux .>= 0)
			act[l] = 2*soln[:aaVal][l] .- 1
		end
	end

	unusedLayers = filter(l->!(l in useLayers), 1:L)
	fixLayerWb(M; useLayers=unusedLayers)
	fixAllAct(M,soln; useLayers=1:(L-1))

	for lIdx=useLayers
		if lIdx < lOut
			hingeExpr[lIdx] = @expression(model, [i=1:nL[lIdx],xi=1:nData], 
				gapN - M[:act][lIdx][i,xi]*M[:preact][lIdx][i,xi] )
			if gapN > 0
				maxGaps[lIdx] = @variable(model, [i=1:nL[lIdx]])
				for i=1:nL[lIdx]
					set_lower_bound(maxGaps[lIdx][i],0.0)
				end
			else
				maxGaps[lIdx] = zeros(nL[lIdx])
			end
		else
			maxGaps[lIdx] = @variable(model, [i=1:nL[lIdx]])
			for i=1:nL[lIdx]
				set_lower_bound(maxGaps[lIdx][i],0.0)
			end
		end

		if lIdx == lOut || gapN > 0
			@constraint(model,[i=1:nL[lIdx],xi=1:nData], 
				length(maxGaps[lIdx])*maxGaps[lIdx][i] >= hingeExpr[lIdx][i,xi])
		end
	end
	@objective(model,Min, sum( sum( maxGaps[lIdx][i] for i=1:nL[lIdx]) for lIdx=useLayers) 
		+ 1.0/(nData*nHO)*bReg + (1.0/nE)*WReg + (1.0/(nData*nHO))*M[:balWObj] + 1.0/(nData*nH)*M[:balb] 
		+ (1.0/nData)*M[:actconstrObj] + (1.0/(nData*nH))*M[:balactObj] )
	
	set_attribute(model, "TimeLimit", timeLim)
	set_attribute(model, "Threads", nThreads)
	set_attribute(model, "NoRelHeurTime",0.0) # Use BnB
	#set_attribute(model, "Method", 2)
	if silent
		set_silent(model)
	end
	optimize!(model)
	println("Termination status: ",termination_status(model))
	println("Primal status: ",primal_status(model))
	if primal_status(model) != MOI.NO_SOLUTION
		WVal,bVal=Dict(),Dict()
		for lIdx=useLayers
			WVal[lIdx] = round.(value.(W[lIdx]))
			bVal[lIdx] = round.(value.(b[lIdx]))
			println("Max gaps: ",round.(value.(maxGaps[lIdx]); digits=2))
		end
		println("Optimal value: ",objective_value(model))
		println("Optimal bound: ",objective_bound(model))
		println("Solve time: ",solve_time(model))

		for lIdx=useLayers
			WFlux = Flux.trainable(fluxmodel).layers[lIdx].weight
			bFlux = Flux.trainable(fluxmodel).layers[lIdx].bias
			WFlux[:,:] = Float32.(WVal[lIdx][:,:])
			bFlux[:] = Float32.(bVal[lIdx][:])
			println("Average |W[",lIdx,"]| saturation: ",
				mean(abs.(WVal[lIdx])), " with std: ",std(abs.(WVal[lIdx])))
			println("Average |b[",lIdx,"]| saturation: ",
				mean(abs.(bVal[lIdx])), " with std: ",std(abs.(bVal[lIdx])), " with maxabs: ",maximum(abs.(bVal[lIdx])) )
		end
		evaluateModel(fluxmodel,opts,data,soln; updateBest=false)
		println("Best accuracy with quantised activation:   ",soln[:q_test_acc1]," ",soln[:q_test_acc2])
		if checkAct
			act2=Dict()
			act2[0] = act[0]
			for l=1:(L-1)
				WFlux = soln[:fluxmodel].layers[l].weight
				bFlux = soln[:fluxmodel].layers[l].bias
				u = (WFlux*act2[l-1] .+ bFlux .>= 0)
				act2[l] = 2*u .- 1
				println("act[$l] discr: ",sum(abs.(act[l]-act2[l])))
			end
		end
	else
		println("No update of weights and biases.")
	end
	unfixLayerWb(M; useLayers=unusedLayers)
	unfixAllAct(M; useLayers=1:(L-1))
	return soln
end
#***************

# Setup running options
#=
opts=Dict()
opts[:nHL]=(28^2,32,)
opts[:alg] = "NoRel"
#opts[:alg] = "BCD"
opts[:bcdopts]=Dict(:X=>true,:fH=>true,:bH=>false)
opts[:bits]=1  # bits 0 (no quantisation); bits -1 (binarisation of weights {-1,1})
opts[:nData]=100
opts[:permdata] = true
if opts[:alg] == "BCD"
	opts[:McCormick] = false
else
	opts[:McCormick] = true
end
opts[:hingeLgap] = 4 
opts[:timelimit] = 3600
#opts[:WDensity] = 0.7
#opts[:polish] = true
#opts[:proxpt] = 1.0
#opts[:gapH] = 4.0
opts[:usebReg] = true
opts[:balb] = false
ttime = @elapsed M = setupMICPModel(opts)
data = M[:data]
if opts[:alg] == "NoRel"
	ttime += @elapsed soln = solveMICPAiO(M,opts)
elseif opts[:alg] == "BCD"
	ttime += @elapsed soln = solveMICPBCD(M,opts)
end
soln[:ttime] = ttime
println("Finished after ",round(soln[:ttime];digits=2)," seconds.\n")
printTableRow(soln[:fluxmodel],opts,data,soln)

if haskey(opts,:polish) && opts[:polish]
	ttime += @elapsed soln = polishHiddenLayerWeights(opts,soln; M=M)
	soln[:ttime] = ttime
	println("Finished after ",round(soln[:ttime];digits=2)," seconds.\n")
	printTableRow(soln[:fluxmodel],opts,data,soln; rowtitle=opts[:alg]*"+")
end
=#
######End of running
