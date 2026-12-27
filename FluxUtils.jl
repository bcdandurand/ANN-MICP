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

function printTableRow(model,opts,data,soln; rowtitle=opts[:alg])
	print(rowtitle,"&  ",opts[:nData])
	print("&  ")
	for l=2:length(opts[:nHL])
		print(opts[:nHL][l])
		if l<length(opts[:nHL])
			print("x")
		end
	end
	train_acc1,train_acc2,loss = simple_accuracy(model, data[:train_x],data[:train_y],opts[:useSoftmax],opts[:loss_fnc])
	test_acc1,test_acc2,_ = simple_accuracy(model, data[:test_x],data[:test_y],opts[:useSoftmax],opts[:loss_fnc])

	print("&  ",opts[:lossdescr])
	print("&  ",Int(round(soln[:ttime])))
	if haskey(soln,:opt)
		@printf("&  %.4f",soln[:opt])
	end
	@printf("&  %.2e",loss)
	if haskey(soln,:q_lossfull)
		@printf("&  %.2e",soln[:q_lossfull])
	end

	print("&  ",round(train_acc1;digits=2))
	if haskey(soln,:q_trainfull_acc1)
		print("&  ",round(soln[:q_trainfull_acc1];digits=2))
	end
	print("&  ",round(test_acc1;digits=2))

	print("&  |",round(train_acc2;digits=2))
	if haskey(soln,:q_trainfull_acc2)
		print("&  ",round(soln[:q_trainfull_acc2];digits=2))
	end
	print("&  ",round(test_acc2;digits=2))

	println("\\\\")

	act=Dict()
	act[0] = data[:train_x]
	for l=1:length(opts[:nHL])
		println("Printing balance of W,b statistics, layer $l: ")
		W = soln[:fluxmodel].layers[l].weight 
		b = soln[:fluxmodel].layers[l].bias
		totalNoW = length(W)
		noW = Dict()
		for wval=-1:1
			noW[wval] = sum(W .== wval)
			noW[wval,:p] = 100*noW[wval]/totalNoW
			@printf("Layer %2d, No. of W = %2d: %8d  (%6.2f%%)\n",l,wval,noW[wval],noW[wval,:p])
		end
		@printf("Sum of b[%d] = %6.0f\n",l,sum(b))
		if l<length(opts[:nHL])
			act[l] = 2.f0*(W*act[l-1] .+ b .>= 0) .- 1.f0
			println("act[$l] stats:  mean ", mean(act[l]), " std ",std(act[l]))
		end
	end
	flush(stdout)
end
