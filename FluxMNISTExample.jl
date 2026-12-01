# From: https://github.com/FluxML/model-zoo/blob/master/vision/mlp_mnist/mlp_mnist.jl
# Simple multi-layer perceptron, for the MNIST hand-written digits.
# This example does not use a GPU, it's small enough not to need one.

using Flux, Zygote, MLDatasets, JLD2, Statistics, Printf, Random
include("FluxQuant.jl")
include("FluxActFnc.jl")

folder = "runs"  # sub-directory in which to save
isdir(folder) || mkdir(folder)

function generateFilename(nHL,a1,a2,bits,nData=60000)
	bWFile = "simple"
	for h=1:length(nHL)
		bWFile = bWFile*string(nHL[h])
		if h<length(nHL)
			bWFile = bWFile*"x"
		end
	end
	if nData < 60000
		bWFile = bWFile*"d"*string(nData)*"-"
	end
	bWFile = bWFile*"a"*string(a1)*"-"*string(a2)*"-"
	if bits > 0
		bWFile = bWFile*"Q"*string(bits)
	elseif bits < 0
		bWFile = bWFile*"B"
	end
	return bWFile
end



# Our model is very simple: Its first "hidden layer" has "neurons" each connected to every input pixel.
# Each hidden layer has a sigmoid nonlinearity, and is connected to every "neuron" in the output layer.
# Finally, softmax produces probabilities, i.e. positive numbers which add up to 1:

function generateFullyConnectedModel(nHL; act=tanh, bits=0, useSoftmax=true)
	chain_args=[]
	nHLLen = length(nHL)
	for l=2:nHLLen
		if bits > 0
			push!(chain_args,QuantDense(nHL[l-1],nHL[l], act;bits=bits))
		elseif bits < 0
			push!(chain_args,BinarizeDense(nHL[l-1],nHL[l], act))
		else
			push!(chain_args,Dense(nHL[l-1],nHL[l], act))
		end
	end
	if bits > 0
		push!(chain_args,QuantDense(nHL[nHLLen],10;bits=bits))
	elseif bits < 0
		push!(chain_args,BinarizeDense(nHL[nHLLen],10))
	else
		push!(chain_args,Dense(nHL[nHLLen],10))
	end
	if useSoftmax
		push!(chain_args, softmax)
	end
	return Chain(chain_args...)
end

#===== DATA =====#

# Calling MLDatasets.MNIST() will dowload the dataset if necessary,
# and return a struct containing it.
# It takes a few seconds to read from disk each time, so do this once:
function getMNISTData(opts; rando=false, data=Dict())
	nData = opts[:nData]
	train_data_full = data[:train_data_full] = MLDatasets.MNIST()  # i.e. split=:train
	dIdx = 1:60000
	if rando
		dIdx = randperm(60000)
	end
	data[:Xi] = dIdx[1:nData]
	train_data = data[:train_data] = MLDatasets.MNIST(train_data_full.metadata, train_data_full.split, 
		train_data_full.features[:,:,data[:Xi]], train_data_full.targets[data[:Xi]])

	test_data = data[:test_data] = MLDatasets.MNIST(split=:test)

	data[:train_x_full] = reshape(train_data_full.features, 28^2, :)
	data[:train_y_full] = Flux.onehotbatch(train_data_full.targets, 0:9)
	data[:train_x] = reshape(train_data.features, 28^2, :)
	data[:train_y] = Flux.onehotbatch(train_data.targets, 0:9)
	data[:test_x] = reshape(test_data.features, 28^2, :)
	data[:test_y] = Flux.onehotbatch(test_data.targets, 0:9)
	data[:filename] = opts[:filename]
	data[:nHL] = opts[:nHL]
	#return train_data,test_data

	return data
end

# train_data.targets is a 60000-element Vector{Int}, of labels from 0 to 9.
# Flux.onehotbatch([0,1,9], 0:9) makes a matrix of 0 and 1.
# train_data.features is a 28×28×60000 Array{Float32, 3} of the images.
# We need a 2D array for our model. Let's combine the reshape needed with
# other pre-processing, in a function:

function simple_loader(data::MNIST; batchsize::Int=100)
	x2dim = reshape(data.features, 28^2, :)
	yhot = Flux.onehotbatch(data.targets, 0:9)
	Flux.DataLoader((x2dim, yhot); batchsize, shuffle=true)
end


#===== ACCURACY =====#

# We're going to log accuracy and loss during training. There's no advantage to
# calculating these on minibatches, since MNIST is small enough to do it at once.

function simple_accuracy(in_model, data::MNIST, useSoftmax, loss_fnc=nothing)
	(x, y) = only(simple_loader(data; batchsize=length(data)))  # make one big batch
	return simple_accuracy(in_model,x,y,useSoftmax,loss_fnc)
end
function simple_accuracy(in_model, x::Matrix{Float32}, y, useSoftmax, loss_fnc)
	#(x, y) = only(simple_loader(data; batchsize=length(data)))  # make one big batch
	if useSoftmax
		y_hat = in_model(x) #Already softmax'ed
	else
		y_hat = softmax(in_model(x))
	end
	iscorrect = Flux.onecold(y_hat) .== Flux.onecold(y)  # BitVector
	acc1 = round(100 * mean(iscorrect); digits=2)

	#maxP = [maximum(y_hat[:,xi]) for xi=1:size(y_hat)[2]]
	#iscorrect[maxP .<= 0.5] .= 0
	#acc2 = round(100 * mean(iscorrect); digits=2)
	iscorrect2 = [sum( y_hat[:,xi].*y[:,xi] ) for xi=1:size(y)[2]] .> 0.5
	acc2 = round(100* mean(iscorrect2); digits=2)

	loss = ce_exact(y_hat,y)
	#loss = loss_fnc(y_hat, y)  # did not include softmax in the model

	return acc1,acc2,loss
end
function compute_loss(in_model, x::Matrix{Float32}, y, loss_fnc)
	#(x, y) = only(simple_loader(data; batchsize=length(data)))  # make one big batch
	y_hat = in_model(x) 
	return loss_fnc(y_hat, y)  # did not include softmax in the model
end


#@show Flux.crossentropy(model(x1), y1);  # This will be our loss function
#@show Flux.hinge_loss(model(x1), y1);  # This will be our loss function
#@show Flux.mse(model(x1), y1);  # This will be our loss function
#===== TRAINING =====#

#Exact cross-entropy loss
function ce_exact(yhat,y)
	return Flux.crossentropy(yhat, y; eps=0)
end
function hinge_loss4(yhat, y; agg = mean)
  agg(max.(0.f0, 4.f0 .- yhat .* (2.f0*y.-1.f0)))
end
function hinge_loss8(yhat, y; agg = mean)
  agg(max.(0.f0, 8.f0 .- yhat .* (2.f0*y.-1.f0)))
end
function hinge_loss12(yhat, y; agg = mean)
  agg(max.(0.f0, 12.f0 .- yhat .* (2.f0*y.-1.f0)))
end

function setOptDefaults(opts=Dict())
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

	opts[:tanhp] = tanhp = haskey(opts,:tanhp) ? opts[:tanhp] : 0	#steepness of tanh

	print("Tanh steepness factor: ",tanhp)
	if tanhp == 0
		println(" (quantised activation)")
	else
		println("")
	end

	opts[:gem] = gem = haskey(opts,:gem) ? opts[:gem] : 0	#geminating width of tanh (0 value yields normal tanh)
	println("Tanh gemination width: ",gem)
	#print("&  tanh",opts[:tanhp],"-",opts[:gem])
	opts[:nData] = nData = haskey(opts,:nData) ? opts[:nData] : 60000
	println("Number of training samples: ",nData)
	opts[:nEpochs] = nEpochs = haskey(opts,:nEpochs) ? opts[:nEpochs] : 100
	println("Number of training epochs: ",nEpochs)
	opts[:useSoftmax] = useSoftmax = haskey(opts,:useSoftmax) ? opts[:useSoftmax] : true
	println("Softmax built into model: ",useSoftmax)
	opts[:useWReg] = useWReg = haskey(opts,:useWReg) ? opts[:useWReg] : false
	println("Using weight regularisation: ",useWReg)
	opts[:loss_fnc] = haskey(opts,:loss_fnc) ? opts[:loss_fnc] : (useSoftmax ? Flux.crossentropy : Flux.logitcrossentropy)
	opts[:batchsize] = batchsize = haskey(opts,:batchsize) ? opts[:batchsize] : 100
	println("Using batch size: ",batchsize)
	opts[:useLatent] = useLatent = haskey(opts,:useLatent) ? opts[:useLatent] : false

	opts[:nGD] = nGD = haskey(opts,:nGD) ? opts[:nGD] : 1
	println("Number of gradient descents per mini-batch: ",nGD)
	opts[:SGDParams] = haskey(opts,:SGDParams) ? opts[:SGDParams] : []

	if !haskey(opts,:act)
		opts[:act] = act = actfncs[tanhp,gem]
	else
		act = opts[:act]
	end
	if !haskey(opts,:q_act)
		opts[:q_act] = q_act = q_actfncs[tanhp,gem]
	else
		q_act = opts[:q_act] 
	end
	opts[:lossdescr] = "CE"
	
	if haskey(opts,:filename)
		fname = opts[:filename]
		opts[:filename] = fname*".jld2"
	else
		fname = generateFilename(nHL,tanhp,gem,bits)
		fname = joinpath(folder, fname)
		opts[:filename] = fname*".jld2"
	end
	println("Using filename: ",opts[:filename])

	return opts
end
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
	println("Using weight regularisation: ",useWReg)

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
function setupMICPModel(opts=Dict(); fluxmodel=nothing, M=Dict())
	setOptDefaultsMICP(opts)
	if fluxmodel==nothing
		fluxmodel = generateFullyConnectedModel(opts[:nHL]; act=opts[:q_act], bits=0, useSoftmax=opts[:useSoftmax])
	end
	M[:fluxmodel] = fluxmodel
	permdata = haskey(opts,:permdata) ? opts[:permdata] : false
	M[:data] = opts[:data] = data = getMNISTData(opts; rando=permdata)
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
	M[:nE] = nE = sum( nL[l]*nL[l-1] for l=1:L)

	eta = Dict()
	eta[1,1],eta[1,-1] = 0,1.0/256
	for l=2:(L-1)
		eta[l,1],eta[l,-1] = 0,1
	end
	M[:eta] = opts[:eta] = eta

	M[:uu] = uu = Dict()
	M[:act] = act = Dict()
	act[0] = data[:train_x]
	act[L] = 2*data[:train_y] .- 1.f0
	M[:gapL] = gapL = opts[:hingeLgap]
	
	M[:model] = model = direct_model(Gurobi.Optimizer())
	for lIdx=1:(L-1)
		uu[lIdx,:act] = @variable(model, [i=1:nL[lIdx],xi=1:nData], Bin)
		act[lIdx] = @expression(model, [i=1:nL[lIdx],xi=1:nData], 2*uu[lIdx,:act][i,xi] - 1)
	end
	M[:W],M[:b],M[:preact] = W,b,preact = Dict(),Dict(),Dict()
	WAbs,bAbs=Dict(),Dict()
	hingeExpr,hingeTerms=Dict(),Dict()
	M[:hingeExpr] = hingeExpr
	maxGaps=Dict()
	WRegTerms,bRegTerms=Dict(),Dict()
	M[:WMax] = opts[:WMax] = WMax = opts[:bits] > 0 ? opts[:bits] : 1
	M[:WMin] = opts[:WMin] = WMin = -WMax
	for lIdx=1:L
		W[lIdx] = @variable(model, [i=1:nL[lIdx],j=1:nL[lIdx-1]])
		b[lIdx] = @variable(model, [i=1:nL[lIdx]])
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
			@constraint(model, [i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData], 
				uu[lIdx-1,:act][j,xi] --> { uu[lIdx,:preact][i,j,xi] == W[lIdx][i,j] })
			@constraint(model, [i=1:nL[lIdx],j=1:nL[lIdx-1],xi=1:nData], 
				!uu[lIdx-1,:act][j,xi] --> { uu[lIdx,:preact][i,j,xi] == 0 })
			else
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
			preact[lIdx] = @expression(model, [i=1:nL[lIdx], xi=1:nData], 
				sum( W[lIdx][i,j]*act[lIdx-1][j,xi] for j=1:nL[lIdx-1] ) + b[lIdx][i] )
		end
	end
	for lIdx=1:(L-1)
		@constraint(model, [i=1:nL[lIdx],xi=1:nData],  
			uu[lIdx,:act][i,xi] --> {eta[lIdx,1] <= preact[lIdx][i,xi]} )
		@constraint(model, [i=1:nL[lIdx],xi=1:nData], 
			!uu[lIdx,:act][i,xi] --> {preact[lIdx][i,xi] <= -eta[lIdx,-1]} )
	end

	uu[:softmax] = @variable(model,[xi=1:nData])
	hingeExpr[L] = @expression(model, [i=1:nL[L],xi=1:nData], gapL - act[L][i,xi]*(preact[L][i,xi] - uu[:softmax][xi]) )
	hingeTerms[L] = @variable(model, [i=1:nL[L],xi=1:nData])
	for i=1:nL[L],xi=1:nData
		set_lower_bound(hingeTerms[L][i,xi],0.0)
	end
	@constraint(model,[i=1:nL[L],xi=1:nData], 3*hingeTerms[L][i,xi] >= hingeExpr[L][i,xi])
	@constraint(model,[i=1:nL[L],xi=1:nData], 3*hingeTerms[L][i,xi] >= 3*hingeExpr[L][i,xi] - 2*gapL)

	M[:WReg] = WReg = 0.0
	if haskey(opts,:WDensity)
		M[:WReg] = WReg = @variable(model)
		set_lower_bound(WReg,0)
		for lIdx=1:L
			uu[lIdx,:W] = @variable(model,[i=1:nL[lIdx],j=1:nL[lIdx-1]])
			@constraint(model,[i=1:nL[lIdx],j=1:nL[lIdx-1]], uu[lIdx,:W][i,j] >= -W[lIdx][i,j])
			@constraint(model,[i=1:nL[lIdx],j=1:nL[lIdx-1]], uu[lIdx,:W][i,j] >=  W[lIdx][i,j])
		end
		@constraint(model, WReg >= sum(sum(uu[lIdx,:W][i,j] for i=1:nL[lIdx],j=1:nL[lIdx-1]) for lIdx=1:L) -opts[:WDensity]*nE)
	end
	M[:bReg] = bReg = 0.0
	for lIdx=1:L
		uu[lIdx,:b] = @variable(model,[i=1:nL[lIdx]])
		for i=1:nL[lIdx]
			set_lower_bound(uu[lIdx,:b][i],0)
		end
		@constraint(model,[i=1:nL[lIdx]], uu[lIdx,:b][i] >= -b[lIdx][i]-1)
		@constraint(model,[i=1:nL[lIdx]], uu[lIdx,:b][i] >= b[lIdx][i]-1)
	end
	M[:bReg] = bReg = @expression(model, sum( sum(uu[lIdx,:b][i] for i=1:nL[lIdx]) for lIdx=1:L ) )
	
	@objective(model,Min, (1.0/nData)*sum( hingeTerms[L][i,xi] for i=1:nL[L],xi=1:nData) + 1.0/(nData*nHO)*bReg + (1.0/nHO)*WReg)
	return M
end
function fixAllWb(M)
	model=M[:model]
	fluxmodel=M[:fluxmodel]
	L=M[:L]
	W=M[:W]
	b=M[:b]
	nL=M[:nL]
	for l=1:L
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
function solveMICPModel(M,opts; soln=Dict() )
	model = soln[:model] = M[:model]
	fluxmodel = soln[:fluxmodel] = M[:fluxmodel]
	data = M[:data]
	L=M[:L]
	W=M[:W]
	b=M[:b]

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
		soln[:actVal][0] = M[:act][0]
		soln[:actVal][L] = M[:act][L]
		for lIdx=1:L
			WVal = Flux.trainable(fluxmodel).layers[lIdx].weight
			soln[:WModel][lIdx] = Float32.(round.(value.(W[lIdx])))
			WVal[:,:] = soln[:WModel][lIdx][:,:]
			bVal = Flux.trainable(fluxmodel).layers[lIdx].bias
			soln[:bModel][lIdx] = Float32.(round.(value.(b[lIdx])))
			bVal[:] = soln[:bModel][lIdx][:]
		end
		fixLayerWb(M; useLayers=[1,])
		optimize!(model)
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
			

			#println("Average     W[",l,"]           : ",mean(W[l]), " with std: ",std(W[l]))
			#println("Average     b[",l,"]           : ",mean(b[l]), " with std: ",std(b[l]))
			println("Average |W[",lIdx,"]| saturation: ",
				mean(abs.(WVal)), " with std: ",std(abs.(WVal)))
			println("Average |b[",lIdx,"]| saturation: ",
				mean(abs.(bVal)), " with std: ",std(abs.(bVal)), " with maxabs: ",maximum(abs.(bVal)) )
		end
		println("Optimal value: ",objective_value(model))
		println("Optimal bound: ",objective_bound(model))
		println("Solve time: ",solve_time(model))
		unfixLayerWb(M; useLayers=[1,])
		soln[:q_train_acc1],soln[:q_train_acc2],soln[:q_loss] = simple_accuracy(fluxmodel,data[:train_x],data[:train_y],opts[:useSoftmax],opts[:loss_fnc])
		soln[:q_trainfull_acc1],soln[:q_trainfull_acc2],soln[:q_lossfull] = simple_accuracy(fluxmodel,data[:train_x_full],data[:train_y_full],opts[:useSoftmax],opts[:loss_fnc])
		soln[:q_test_acc1],soln[:q_test_acc2],_ = simple_accuracy(fluxmodel,data[:test_x],data[:test_y],opts[:useSoftmax],opts[:loss_fnc])
		println("Full training accuracy (weak/strong) + ce_loss:   ",soln[:q_trainfull_acc1]," ",soln[:q_trainfull_acc2], " + ", soln[:q_lossfull])
		println("Training accuracy (weak/strong) + ce_loss:   ",soln[:q_train_acc1]," ",soln[:q_train_acc2]," + ",soln[:q_loss])
		println("Testing accuracy (weak/strong):   ",soln[:q_test_acc1]," ",soln[:q_test_acc2])
	else
		println("No solution found.")
	end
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
function polishHiddenLayerWeights(M,opts,soln; gapN=4.0, timeLim=300, nThreads=0, silent=false, WReg=1.0, bReg=1.0, useLayers=1:(opts[:L]-1) )
        model = M[:model]
        nData = M[:nData]
        eta = M[:eta]
	lOut = L = M[:L]
	data = M[:data]
	gapO = M[:gapL]
	aaVal = soln[:aaVal]
	fluxmodel = M[:fluxmodel]

        nL = M[:nL]
	nHO = M[:nHO]

        W,b,preact,act=M[:W],M[:b],M[:preact],M[:act]
        WAbs,bAbs=Dict(),Dict()
        hingeExpr=M[:hingeExpr]
        maxGaps=Dict()

	WReg = M[:WReg]
	bReg = M[:bReg]
	
	unusedLayers = filter(l->!(l in useLayers), 1:L)
	fixLayerWb(M; useLayers=unusedLayers)
	fixAllAct(M,soln; useLayers=1:(L-1))

        for lIdx=useLayers
		if lIdx < lOut
			hingeExpr[lIdx] = @expression(model, [i=1:nL[lIdx],xi=1:nData], gapN - act[lIdx][i,xi]*preact[lIdx][i,xi] )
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
                        @constraint(model,[i=1:nL[lIdx],xi=1:nData], length(maxGaps[lIdx])*maxGaps[lIdx][i] >= hingeExpr[lIdx][i,xi])
                        #@constraint(model,[i=1:nL[lIdx],xi=1:nData], 2*maxGaps[lIdx][i] >= -hingeExpr[lIdx][i,xi] - 1)
                end
        end
	@objective(model,Min, sum( sum( maxGaps[lIdx][i] for i=1:nL[lIdx]) for lIdx=useLayers) + 1.0/(nData*nHO)*bReg + (1.0/nHO)*WReg)
        
        set_attribute(model, "TimeLimit", timeLim)
        set_attribute(model, "Threads", nThreads)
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
                #loadMNIST_Soln(ann, ""; soln=ann.params, W=WVal,b=bVal)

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
		soln[:q_train_acc1],soln[:q_train_acc2],soln[:q_loss] = simple_accuracy(fluxmodel,data[:train_x],data[:train_y],opts[:useSoftmax],opts[:loss_fnc])
		soln[:q_trainfull_acc1],soln[:q_trainfull_acc2],soln[:q_lossfull] = simple_accuracy(fluxmodel,data[:train_x_full],data[:train_y_full],opts[:useSoftmax],opts[:loss_fnc])
		soln[:q_test_acc1],soln[:q_test_acc2],_ = simple_accuracy(fluxmodel,data[:test_x],data[:test_y],opts[:useSoftmax],opts[:loss_fnc])
		println("Best accuracy with quantised activation:   ",soln[:q_test_acc1]," ",soln[:q_test_acc2])
        else
                println("No update of weights and biases.")
        end
	unfixLayerWb(M; useLayers=unusedLayers)
	unfixAllAct(M; useLayers=1:(L-1))
        return soln
end
#***************

function setupSGDSTEModel(opts=Dict(); model=nothing)

	setOptDefaults(opts)

	if model==nothing
		model = generateFullyConnectedModel(opts[:nHL]; act=opts[:act], bits=opts[:bits], useSoftmax=opts[:useSoftmax])
	end
	
	#p1 = model(rand(Float32, 28^2))  # run model on random data shaped like an image
	#@show sum(p1) ≈1;
	#p3 = model(rand(Float32, 28^2, 3))  # ...or on a batch of 3 fake, random "images"
	#@show sum(p3; dims=1);  # all approx 1. Last dim is batch dim.
	permdata = haskey(opts,:permdata) ? opts[:permdata] : false
	data = getMNISTData(opts; rando=permdata)

	soln = trainSGDSTE(model, data, opts)
	
	fluxmodel = soln[:fluxmodel] = generateFullyConnectedModelFromState(opts[:filename], opts[:nHL]; act=opts[:q_act], bits=opts[:bits], useSoftmax=opts[:useSoftmax])
	soln[:q_train_acc1],soln[:q_train_acc2],soln[:q_loss] = simple_accuracy(fluxmodel,data[:train_x],data[:train_y],opts[:useSoftmax],opts[:loss_fnc])
	if opts[:nData] < 60000
		soln[:q_trainfull_acc1],soln[:q_trainfull_acc2],soln[:q_lossfull] = simple_accuracy(fluxmodel,data[:train_x_full],data[:train_y_full],opts[:useSoftmax],opts[:loss_fnc])
	end
	soln[:q_test_acc1],soln[:q_test_acc2],_ = simple_accuracy(fluxmodel,data[:test_x],data[:test_y],opts[:useSoftmax],opts[:loss_fnc])
	println("Best accuracy with quantised activation:   ",soln[:q_test_acc1]," ",soln[:q_test_acc2])

	W,b = Dict(),Dict()
	for l=1:length(opts[:nHL])
		W[l] = soln[:fluxmodel].layers[l].weight
		b[l] = soln[:fluxmodel].layers[l].bias
		#println("Average     W[",l,"]           : ",mean(W[l]), " with std: ",std(W[l]))
		#println("Average     b[",l,"]           : ",mean(b[l]), " with std: ",std(b[l]))
		println("Average |W[",l,"]| saturation: ",mean(abs.(W[l])), " with std: ",std(abs.(W[l])))
		println("Average |b[",l,"]| saturation: ",mean(abs.(b[l])), " with std: ",std(abs.(b[l])), " with maxabs: ",maximum(abs.(b[l])) )
	end
	
	#filename2 = fname*"q.jld2"
	JLD2.jldsave(opts[:filename]; model_state = Flux.state(soln[:fluxmodel])) # |> cpu)
	return data,soln
end

#The following fields of opts are used: :batchsize, :loss_fnc, :useSoftmax, :filename, :useWReg, :nEpochs,
function trainSGDSTE(model, data, opts; soln=Dict(), preferAcc=true)
	# Make a dataloader using the desired batchsize:
	#train_loader = simple_loader(train_data; batchsize = opts[:batchsize])
	train_loader = Flux.DataLoader((data[:train_x],data[:train_y]); batchsize = opts[:batchsize], shuffle=true)
	loss_fnc = opts[:loss_fnc]

	if preferAcc
		train_acc1,train_acc,loss = simple_accuracy(model, data[:train_x],data[:train_y],opts[:useSoftmax],loss_fnc)
		test_acc1,test_acc,_ = simple_accuracy(model, data[:test_x],data[:test_y],opts[:useSoftmax],loss_fnc)
		best_test_acc = test_acc
		best_train_acc = train_acc
		soln[:train_acc1],soln[:train_acc],soln[:loss] = train_acc1,train_acc,loss
		soln[:test_acc1],soln[:test_acc] = test_acc1,test_acc
	else
		soln[:loss] = loss = compute_loss(model, data[:train_x],data[:train_y],loss_fnc)
	end
	best_loss = loss
	println("saved to ", data[:filename], " after ", 0, " epochs")

	# Initialise storage needed for the Adam optimiser, with our chosen learning rate:
	if opts[:useWReg]
		opt_rule = OptimiserChain(WeightDecay(), Adam(opts[:SDGParams]...))
		opt_state = Flux.setup(opt_rule, model)
	else
		if haskey(opts,:SGD) && opts[:SGD] == :Adam
			opt_state = Flux.setup(Adam(opts[:SGDParams]...), model) #No regularisation of W
		else
			opt_state = Flux.setup(Descent(opts[:SGDParams]...), model) #No regularisation of W
		end
	end
#=
	if opts[:useProx] > 0 
		WCtr,bCtr = Dict(),Dict()
		WProx,bProx = Dict(),Dict()
		WLat,bLat = Dict(),Dict()
		useLatent = haskey(opts,:useLatent) ? opts[:useLatent] : false
		for l=1:length(opts[:nHL])
			theta = Flux.trainable(model).layers[l]
			WCtr[l] = zeros(Float32,size(theta.weight)...)
			WProx[l] = zeros(Float32,size(theta.weight)...)
			bCtr[l] = zeros(Float32,size(theta.bias)...)
			bProx[l] = zeros(Float32,size(theta.bias)...)
			if useLatent
				WLat[l] = zeros(Float32,size(theta.weight)...)
				bLat[l] = zeros(Float32,size(theta.bias)...)
			end
		end
		rho = opts[:rho0]
	else
		rho = 0
	end
=#
	for epoch in 1:opts[:nEpochs]
		#loss = 0.0
		loss = 1e6
		#Flux.freeze!(opt_state.layers[nLayers-(epoch-1)%nLayers])
		sub_it=1 # Tracks (x,y) iterations
		gs_mag = 0.0
		prox_mag = 0.0
		for (x, y) in train_loader
			# Compute the loss and the gradients:
			for i=1:opts[:nGD] #Number of gradient descent steps
				if opts[:useSoftmax]
					if haskey(opts,:useHingeLoss) && opts[:useHingeLoss]
						l, gs = Flux.withgradient(m -> Flux.hinge_loss(m(x), y), model)
					else
						l, gs = Flux.withgradient(m -> loss_fnc(m(x), y), model)
					end
					#l, gs = Flux.withgradient(m -> hinge_loss_mnist(m(x), y), model)
				else
					# did not include softmax in the model
					if haskey(opts,:useHingeLoss) && opts[:useHingeLoss]
						l, gs = Flux.withgradient(m -> hinge_loss8(m(x), y), model)
					else
						l, gs = Flux.withgradient(m -> loss_fnc(m(x), y), model)
					end
				end
#=
				if opts[:useProx] > 0 && rho > 0
					gs_mag = 0.0
					prox_mag = 0.0
					for l=1:length(opts[:nHL])
						W = Flux.trainable(model).layers[l].weight
						b = Flux.trainable(model).layers[l].bias
						if opts[:bits] > 0
							WProx[l][:,:] = quantize_crop(W,opts[:bits]) - WCtr[l][:,:]
							bProx[l][:] = quantize(b,opts[:bits]) - bCtr[l][:]
						else
							WProx[l][:,:] = W[:,:] - WCtr[l][:,:]
							bProx[l][:] = b[:] - bCtr[l][:]
						end
						gs[1].layers[l].weight[:,:] += rho*WProx[l][:,:]
						gs[1].layers[l].bias[:] += rho*bProx[l][:]
						gs_mag += sum((gs[1].layers[l].weight).^2)
						gs_mag += sum((gs[1].layers[l].bias).^2)
						prox_mag += sum(WProx[l].^2)
						prox_mag += sum(bProx[l].^2)
					end
					gs_mag = sqrt(gs_mag)
					prox_mag = sqrt(prox_mag)
				end
=#
				if haskey(opts,:useWNormL2) && opts[:useWNormL2] > 0
					for l=1:length(opts[:nHL])
						W = Flux.trainable(model).layers[l].weight
						b = Flux.trainable(model).layers[l].bias
						gs[1].layers[l].weight[:,:] += opts[:useWNormL2]*W[:,:]
					end
				end
				if haskey(opts,:useWNormL1) && opts[:useWNormL1] > 0
					for l=1:length(opts[:nHL])
						W = Flux.trainable(model).layers[l].weight
						b = Flux.trainable(model).layers[l].bias
						gs[1].layers[l].weight[:,:] += opts[:useWNormL1]*sign.(W[:,:])
					end
				end
				# Update the model parameters (and the Adam momenta):
				Flux.update!(opt_state, model, gs[1])


				# Projecting weights onto bounds
				if opts[:bits] > 0
					for l=1:length(opts[:nHL])
						W = Flux.trainable(model).layers[l].weight
						W[W.<-opts[:bits]] .= -opts[:bits]
						W[W.>opts[:bits]] .= opts[:bits]
					end
				else
					for l=1:length(opts[:nHL])
						W = Flux.trainable(model).layers[l].weight
						W[W.<-1] .= -1.f0
						W[W.>1] .= 1.f0
					end
				end
				# Projecting (latent) weights onto subspace summing to zero going into each node
				if haskey(opts,:balW) && opts[:balW]
					for l=1:length(opts[:nHL])
						W = Flux.trainable(model).layers[l].weight
						for i=1:size(W)[1]
							meanW = mean(W[i,:])
							W[i,:] = W[i,:] .- meanW
						end
					end
				end
				

				if haskey(opts,:bZero) && opts[:bZero]
					# Fixing all biases to zero
					for l=1:length(opts[:nHL])
						b = Flux.trainable(model).layers[l].bias
						b[:] .= 0.f0
					end
				end
			end # End of GD descent steps
			
			#=
			if opts[:useProx] == 2
				for l=1:length(opts[:nHL])
					W = Flux.trainable(model).layers[l].weight
					b = Flux.trainable(model).layers[l].bias
					if useLatent
						if opts[:bits] > 0
							WProx[l][:,:] = quantize_crop(W,opts[:bits]) - WCtr[l][:,:]
							bProx[l][:] = quantize(b,opts[:bits]) - bCtr[l][:]
						else
							WProx[l][:,:] = W[:,:] - WCtr[l][:,:]
							bProx[l][:] = b[:] - bCtr[l][:]
						end
						#WLat[l][:,:] = (1.0-1.0/sub_it)*WLat[l][:,:] + 1.0/sub_it*WProx[l][:,:]
						#bLat[l][:] = (1.0-1.0/sub_it)*bLat[l][:] + 1.0/sub_it*bProx[l][:]
						#WLat[l][:,:] += 10.0/(9.0 + sub_it)*WProx[l][:,:]
						#Lat[l][:] += 10.0/(9.0 + sub_it)*bProx[l][:]
						#WCtr[l][:,:] = opts[:bits] > 0 ? quantize_crop(WLat[l],opts[:bits]) : WLat[:,:]
						#bCtr[l][:] = opts[:bits] > 0 ? quantize(bLat[l],opts[:bits]) : bLat[:]
						WCtr[l][:,:] += opts[:bits] > 0 ? quantize_crop(W,opts[:bits]) : W[:,:]
						bCtr[l][:] += opts[:bits] > 0 ? quantize(b,opts[:bits]) : b[:]
						WCtr[l][:,:] /= 2.0
						bCtr[l][:] /= 2.0
					else
						WCtr[l][:,:] = opts[:bits] > 0 ? quantize_crop(W,opts[:bits]) : W[:,:]
						bCtr[l][:] = opts[:bits] > 0 ? quantize(b,opts[:bits]) : b[:]
					end

				end
				if haskey(opts,:printsubits) && opts[:printsubits]
					acc1,acc2,l_obj = simple_accuracy(model, x, y, opts[:useSoftmax], loss_fnc)
					train_acc1,train_acc,loss = simple_accuracy(model, data[:train_x],data[:train_y],opts[:useSoftmax],loss_fnc)
					test_acc1,test_acc,_ = simple_accuracy(model, data[:test_x],data[:test_y],opts[:useSoftmax],loss_fnc)
					if train_acc > best_train_acc
						best_train_acc = train_acc
						best_test_acc = test_acc
						best_loss = loss
						JLD2.jldsave(data[:filename]; model_state = Flux.state(model))
					end
					@printf("Step; %5d; subproblem stats: %6.2f; %.2e; %6.2f; %6.2f; %6.2f; %6.2f; best: %6.2f; %6.2f\n",
						sub_it,l_obj,prox_mag,gs_mag,acc2,train_acc,test_acc,best_train_acc,best_test_acc)
					flush(stdout)
					flush(stderr)
				end
				if haskey(opts,:WbInt) && opts[:WbInt] == 1
					for l=1:length(opts[:nHL])
						W = Flux.trainable(model).layers[l].weight
						b = Flux.trainable(model).layers[l].bias
						W[:,:] = WCtr[l][:,:]
						b[:] = bCtr[l][:]
						#W[:,:] = WLat[l][:,:]
						#b[:] = bLat[l][:]
					end
				elseif haskey(opts,:WbInt) && opts[:WbInt] == 2
					for l=1:length(opts[:nHL])
						W = Flux.trainable(model).layers[l].weight
						b = Flux.trainable(model).layers[l].bias
						if opts[:bits] > 0
							W[:,:] = Float32.(rand(-opts[:bits]:opts[:bits],size(W)...)) #Forget last W
							b[:] = zeros(Float32,size(b)...) #Forget last b
						else
							W[:,:] = 2.f0*rand(Float32,size(W)...) .- 1.f0  #Forget last W
							b[:] = zeros(Float32,size(b)...) #Forget last b
						end
					end
				end
			end
			=#
			sub_it += 1
		end
		#Flux.thaw!(opt_state.layers[nLayers-(epoch-1)%nLayers])
		if opts[:useProx] == 1
			for l=1:length(opts[:nHL])
				W = Flux.trainable(model).layers[l].weight
				WCtr[l][:,:] = quantize_crop(W[:,:],opts[:bits])
				b = Flux.trainable(model).layers[l].bias
				bCtr[l][:] = quantize(b[:],opts[:bits])
				if haskey(opts,:WbInt) && opts[:WbInt] == 1
					W[:,:] = WCtr[l][:,:]
					b[:] = bCtr[l][:]
				elseif haskey(opts,:WbInt) && opts[:WbInt] == 2
					if opts[:bits] > 0
						W[:,:] = Float32.(rand(-opts[:bits]:opts[:bits],size(W)...)) #Forget last W
						b[:] = zeros(Float32,size(b)...) #Forget last b
					else
						W[:,:] = 2.f0*rand(Float32,size(W)...) .- 1.f0  #Forget last W
						b[:] = zeros(Float32,size(b)...) #Forget last b
					end
				end
			end
		end
	
		# Report on train and test
		if preferAcc
			train_acc1,train_acc,loss = simple_accuracy(model, data[:train_x],data[:train_y],opts[:useSoftmax],loss_fnc)
			test_acc1,test_acc,_ = simple_accuracy(model, data[:test_x],data[:test_y],opts[:useSoftmax],loss_fnc)
			if test_acc > best_test_acc
				best_test_acc = test_acc
				best_train_acc = train_acc
				best_loss = loss
				JLD2.jldsave(data[:filename]; model_state = Flux.state(model))
				soln[:train_acc1],soln[:train_acc],soln[:loss] = train_acc1,train_acc,loss
				soln[:test_acc1],soln[:test_acc] = test_acc1,test_acc
				#@printf("After epoch %4d  %8.4f  %6.2f  %6.2f best train/test %6.2f  %6.2f\n",epoch,loss,train_acc,test_acc,best_train_acc,best_test_acc)
			end
			if mod(epoch,100)==0 || epoch <= 100 || epoch == opts[:nEpochs]
				@printf("After epoch %4d  %.2e  %6.2f  %6.2f best train/test %6.2f  %6.2f\n",epoch,loss,train_acc,test_acc,best_train_acc,best_test_acc)
			end
		else
			loss = compute_loss(model, data[:train_x],data[:train_y],loss_fnc)
			if loss < best_loss
				best_loss = loss
				JLD2.jldsave(data[:filename]; model_state = Flux.state(model))
			end
			@printf("After epoch %4d  %.2e  %6.2f  %6.2f\n",epoch,loss,train_acc,test_acc)
		end
		flush(stdout)
		flush(stderr)
	end
	if preferAcc
		println("Best testing accuracy: ",best_test_acc)
	else
		println("Best loss: ",best_loss)
	end
	return soln
end

function generateFullyConnectedModelFromState(filename, nHL; act=act, bits=0, useSoftmax=true)
	model = JLD2.load(filename, "model_state")
	nLayers = length(nHL)
	chain_args=[]
	for l=1:(nLayers-1)
		W=model.layers[l].weight
		b=model.layers[l].bias
		if bits > 0
			W = quantize(W,bits)
			b = quantize(b,bits)
		elseif bits < 0
			W = binarize(W)
			b = quantize(b,1)
		end
		push!(chain_args,Dense(W,b,act))
	end
	W=model.layers[nLayers].weight
	b=model.layers[nLayers].bias
	if bits > 0
		W = quantize(W,bits)
		b = quantize(b,bits)
	elseif bits < 0
		W = binarize(W)
		b = quantize(b,1)
	end
	push!(chain_args,Dense(W,b))
	if useSoftmax
		push!(chain_args, softmax)
	end
	return Chain(chain_args...)
end

function printTableRow(model,opts,data,soln)
	print(opts[:alg],"&  ",opts[:nData])
	print("&  ")
	for l=2:length(opts[:nHL])
		print(opts[:nHL][l])
		if l<length(opts[:nHL])
			print("x")
		end
	end
	train_acc1,train_acc,loss = simple_accuracy(model, data[:train_x],data[:train_y],opts[:useSoftmax],opts[:loss_fnc])
	test_acc1,test_acc,_ = simple_accuracy(model, data[:test_x],data[:test_y],opts[:useSoftmax],opts[:loss_fnc])
	#print("&  tanh",opts[:tanhp],"-",opts[:gem])
	print("&  ",opts[:lossdescr])
	print("&  ",Int(round(soln[:ttime])))
	@printf("&  %.2e",loss)
	print("&  ",round(train_acc;digits=2))
	if haskey(soln,:q_lossfull)
		@printf("&  %.2e",soln[:q_lossfull])
		print("&  ",round(soln[:q_trainfull_acc2];digits=2))
		#println("Full training accuracy (weak/strong) + ce_loss:   ",soln[:q_trainfull_acc1]," ",soln[:q_trainfull_acc2], " + ", soln[:q_lossfull])
	end

	print("&  ",round(test_acc;digits=2))
	println("\\\\")
end

#include("verifyMNISTFlux.jl")
#testFlux(filename; actfun=act, bits=bits)
#testFlux(filename; actfun=q_act, bits=bits)

# Setup running options
opts=Dict()
opts[:nHL]=(28^2,32,)
#opts[:alg] = "SGD+STE"
opts[:alg] = "NoRel"
opts[:bits]=1  # bits 0 (no quantisation); bits -1 (binarisation of weights {-1,1})


if opts[:alg] == "SGD+STE"
	opts[:nEpochs]=100
	opts[:tanhp]=0
	opts[:gem]=0
	opts[:nData]=60000
	opts[:batchsize] = 100
	opts[:permdata] = opts[:nData] < 60000 ? true : false
	opts[:useProx] = 0
	#alpha = sum( (opts[:nHL][i-1]+1)*opts[:nHL][i] for i=2:length(opts[:nHL])) + (opts[:nHL][length(opts[:nHL])]+1)*10
	#opts[:useLatent] = true
	opts[:nGD] = 1
	#opts[:printsubits] = true
	opts[:SGD] = :Adam
	opts[:SGDParams] = []
	#opts[:WbInt] = 0
	#opts[:bZero] = true
	#opts[:useSoftmax] = false
	#opts[:useHingeLoss] = true
	#opts[:balW] = true
	#opts[:useWNormL2] = 1.f-5
	#opts[:useWNormL1] = 1.f-5
	ttime = @elapsed data,soln = setupSGDSTEModel(opts)
elseif opts[:alg] == "NoRel" || opts[:alg] == "BnB"
	opts[:nData]=100
	opts[:permdata] = true
	opts[:McCormick] = true
	opts[:hingeLgap] = 4 
	opts[:timelimit] = 3600
	#opts[:WDensity] = 0.7
	ttime = @elapsed M = setupMICPModel(opts)
	data = M[:data]
	ttime += @elapsed soln = solveMICPModel(M,opts)
end
soln[:ttime] = ttime
println("Finished after ",round(soln[:ttime];digits=2)," seconds.\n")
printTableRow(soln[:fluxmodel],opts,data,soln)
######End of running
