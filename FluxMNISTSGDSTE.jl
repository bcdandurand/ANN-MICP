# From: https://github.com/FluxML/model-zoo/blob/master/vision/mlp_mnist/mlp_mnist.jl
# Simple multi-layer perceptron, for the MNIST hand-written digits.
# This example does not use a GPU, it's small enough not to need one.

using Flux, Zygote, MLDatasets, JLD2, Statistics, Printf, Random
include("FluxUtils.jl")

function setOptDefaultsSGDSTE(opts=Dict())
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

function setupSGDSTEModel(opts=Dict(); model=nothing)

	setOptDefaultsSGDSTE(opts)

	if model==nothing
		model = generateFullyConnectedModel(opts[:nHL]; act=opts[:act], bits=opts[:bits], useSoftmax=opts[:useSoftmax])
	end
	nHL = opts[:nHL]
	opts[:L] = L = length(nHL)
	nL = Dict()
	for l=0:(L-1)
		nL[l] = nHL[l+1]
	end
	nL[L] = 10
	opts[:nL] = nL

	nHO = sum(nL[l] for l=1:L)
	nH = sum(nL[l] for l=1:(L-1))
	nE = sum( nL[l]*nL[l-1] for l=1:L)
	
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
	absW,absb,nE,nHO = 0.f0,0.f0,0,0
	for l=1:length(opts[:nHL])
		W[l] = soln[:fluxmodel].layers[l].weight
		b[l] = soln[:fluxmodel].layers[l].bias
		#println("Average     W[",l,"]           : ",mean(W[l]), " with std: ",std(W[l]))
		#println("Average     b[",l,"]           : ",mean(b[l]), " with std: ",std(b[l]))
		println("Average |W[",l,"]| saturation: ",mean(abs.(W[l])), " with std: ",std(abs.(W[l])))
		println("Average |b[",l,"]| saturation: ",mean(abs.(b[l])), " with std: ",std(abs.(b[l])), " with maxabs: ",maximum(abs.(b[l])) )
		absW += sum(abs.(W[l]))
		absb += sum(abs.(b[l]))
		nE += length(W[l])
		nHO += length(b[l])
	end
	println("Average |W| saturation: ",absW/nE,".")
	println("Average |b| saturation: ", absb/nHO,".")

	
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
						gs[1].layers[l].weight[:,:] += opts[:useWNormL2]*W[:,:]
					end
				end
				if haskey(opts,:useWNormL1) && opts[:useWNormL1] > 0
					for l=1:length(opts[:nHL])
						W = Flux.trainable(model).layers[l].weight
						gs[1].layers[l].weight[:,:] += opts[:useWNormL1]*sign.(W[:,:])
					end
				end
				if haskey(opts,:WDensity) && opts[:WDensity] >= 0 && opts[:WDensity] < 1
					nNZW = 0
					nE = 0
					for l=1:length(opts[:nHL])
						W = Flux.trainable(model).layers[l].weight
						nNZW += sum(abs.(W))
						nE += length(W)
					end
					if nNZW > opts[:WDensity]*nE
						for l=1:length(opts[:nHL])
							W = Flux.trainable(model).layers[l].weight
							gs[1].layers[l].weight[:,:] += (1.f0/nE)*sign.(W[:,:])
						end
					end
				end
				if haskey(opts,:WDensityLayer) 
					for l=1:length(opts[:nHL])
						W = Flux.trainable(model).layers[l].weight
						nNZW = sum(abs.(W))
						nE = length(W)
						if nNZW > opts[:WDensityLayer][l]*nE
							W = Flux.trainable(model).layers[l].weight
							gs[1].layers[l].weight[:,:] += (1.f0/nE)*sign.(W[:,:])
						end
					end
				end
				#if haskey(opts,:gapH) && epoch/opts[:nEpochs] > 0.9
				if haskey(opts,:gapH)
					L=length(opts[:nHL])
					act=Dict()
					act[0] = x
					nDataB = size(x)[2]
					s=Dict() #hinge gap subgradients
					z=Dict() #pre-activations
					nE = 0 #total number of W components
					nH = 0 #total number of hidden layer b components
					nHO = 0 #total number of b components
					soln[:gapHSum] = 0.f0
					for l=1:L
						W = Flux.trainable(model).layers[l].weight
						nE += length(W)
						if l<L
							nH += size(W)[1]
						end
						nHO += size(W)[1]
					end
					for l=1:(L-1)
						W = Flux.trainable(model).layers[l].weight
						s[l,:W] = zeros(Float32,size(W)...)
						b = Flux.trainable(model).layers[l].bias
						s[l,:b] = zeros(Float32,size(b)...)
						z[l] = round.(W)*act[l-1] .+ round.(b)
						act[l] = 2*(z[l] .>= 0) .- 1
						for i=1:size(s[l,:W])[1]
							xiMax=1
							GammaMax = opts[:gapH] - act[l][i,1]*z[l][i,1] 
							for xi=2:nDataB
								Gamma = opts[:gapH] - act[l][i,xi]*z[l][i,xi] 
								if Gamma > GammaMax
									xiMax=xi
									GammaMax=Gamma
								end
							end
							if GammaMax > 0
								s[l,:W][i,:] = -act[l][i,xiMax].*(act[l-1][:,xiMax])'
								s[l,:b][i] = -act[l][i,xiMax]
								soln[:gapHSum] += GammaMax
							else
								s[l,:W][i,:] .= 0.f0
								s[l,:b][i] = 0.f0
							end
						end
						gapHWeight = 1.f0/nH
						if haskey(opts,:gapHParam)
							gapHWeight *= opts[:gapHParam]
						end
						gs[1].layers[l].weight[:,:] += gapHWeight*s[l,:W]
						gs[1].layers[l].bias[:] += gapHWeight*s[l,:b]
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

# Setup running options
#=
opts=Dict()
opts[:nHL]=(28^2,32,)
opts[:alg] = "SGD+STE"
opts[:bits]=1  # bits 0 (no quantisation); bits -1 (binarisation of weights {-1,1})

opts[:nEpochs]=10000
opts[:tanhp]=0
opts[:gem]=0
opts[:nData]=100
#opts[:nData]=60000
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
#opts[:WDensity] = 0.2
#opts[:WDensityLayer] = [0.3,0.5]
opts[:gapH] = 4
ttime = @elapsed data,soln = setupSGDSTEModel(opts)
soln[:ttime] = ttime
println("Finished after ",round(soln[:ttime];digits=2)," seconds.\n")
printTableRow(soln[:fluxmodel],opts,data,soln)

if haskey(soln,:gapHSum)
	println("gapHSum: ",soln[:gapHSum],".")
end

#opts[:polish] = true
if haskey(opts,:polish) && opts[:polish]
	include("FluxMNISTMICP.jl")
	ttime += @elapsed soln = polishHiddenLayerWeights(opts,soln; data=data, timeLim=300, checkAct=true)
	soln[:ttime] = ttime
	println("Finished after ",round(soln[:ttime];digits=2)," seconds.\n")
	printTableRow(soln[:fluxmodel],opts,data,soln; rowtitle=opts[:alg]*"+")
end
=#
######End of running
