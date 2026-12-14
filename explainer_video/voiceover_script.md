# Voice-over script


## Opening

Give a language model forty-eight simple facts. Then ask it: who is the coach of the doctor of Orla Bexley?

It has to make two hops. Orla's doctor is Silas. And Silas's coach is Rhea.

Now we make one small change inside the model, at a single layer. And it answers: Arjun.

Arjun is in the facts. But he is Silas's accountant, not his coach.

So what did we change, and why did the reasoning break? That is what this experiment is about.


## The idea

Inside a transformer, every token is a long list of numbers. Think of it as a point in space.

Put many tokens together, and you get a cloud. And that cloud has a shape.

Sometimes it spreads out in many directions. Sometimes it is squeezed into just a few. That is called spectral collapse.

People suspect that collapse hurts reasoning. But seeing two things together doesn't prove that one causes the other.

So we don't just watch. We change the shape ourselves, and check whether the reasoning breaks.

Our hypothesis: squeezing the cloud makes multi-step reasoning worse, and by more than a random change of the same size.


## The test

First, we need a test. Every question comes with forty-eight facts about made-up people, so the model can't rely on memory.

Each link you have to follow is one hop. One hop is a simple lookup. Five hops is a long chain, and one slip ruins everything after it.

Before changing anything, we tested the normal model, Llama three, with eight billion parameters. If it has to answer immediately, it gets about ninety-two percent at one hop. At two hops, it is no better than guessing.

So we let it write out its steps. Now it gets sixty-five percent at two hops, falling to twenty-three percent at seven.

The reason is simple. Each step is right about seventy-nine percent of the time, and those errors multiply.

We run our experiment on two to five hops, where the score has room to move up or down.


## Where we cut in

Llama is a stack of thirty-two layers. We change just one of them: layer fourteen, close to the middle.

Each layer does two things. First attention, then a small feed-forward network. Each one adds its result back to the main stream.

Attention is how a token looks back and collects information. Here, the model is about to name Silas's coach. So this last token looks for matching words earlier in the text, and pulls in what it finds.

Thirty-two attention heads do this in parallel. Their results are joined, and mixed together by one final matrix.

What comes out is the attention output. One row for each token, and four thousand and ninety-six numbers in each row. This is our cloud.

And this is exactly where we cut in: after attention has finished, and before its result joins the main stream.


## The change

Every cloud has a few main directions. The first carries the most energy, then the second, and so on. This falling curve is the spectrum.

Our main edit sharpens it. Strong directions get stronger, weak ones fade, and the total energy stays the same. The cloud gets squeezed.

We also try the opposite, flattening, which spreads the energy out.

But any change could hurt a model, just by disturbing it. So we need a fair control: a random rotation. The shape stays exactly the same. Only the directions change.

And we tune the rotation, so that it moves the tokens by the same amount as the sharpening does.

So if sharpening hurts more than rotating, it is the shape that matters, not just the size of the change.


## The experiment

We took four hundred questions, one hundred for each number of hops.

Every question is answered seven times: by the normal model, with two strengths of shape change, and with two random rotations matched to each one. That makes two thousand eight hundred answers.

Then we score each answer by how many hops it gets right before its first mistake.


## The result

The normal model gets sixty-four percent of the hops right.

Rotating costs about two points, which is borderline.

Sharpening costs more than five.

That is a gap of three point three points, between two changes of the same size. The whole ninety-five percent interval is below zero, so it is unlikely to be luck.

It also holds on the two hundred questions that our first version of this experiment never used.

Flattening, on the other hand, made no clear difference compared with its own rotation. It is the squeezing that hurts.


## Looking inside

To see why, we recorded the attention output at six layers, and asked three questions.

One. How many directions are in use? That is what stable rank, effective rank, participation ratio, top energy and decay slope all measure.

Sharpening cuts the stable rank from six to two and a half. But two layers later, it is almost back to normal. So the rank recovers quickly.

Two. Which directions are in use? Subspace overlap compares them with the normal model.

Here, the damage lasts. After sharpening, later layers stay further from their normal directions than they do after rotating.

Three. Does attention push towards the right person? At layer twenty-two, that push is about five times stronger in correct steps than in wrong ones. Yet their stable rank is practically the same.

And sharpening tips more correct lookups over to the wrong person: four point seven percent, against two point eight for rotation. Mostly the ones the model was least sure about.


## What it means

So what seems to matter is not how many directions the model uses, but which ones.

Our best explanation is that squeezing turns up the loudest directions, and drowns out quieter ones that hold details, like who is whose coach. We haven't proven that part yet.

And there are limits. The effect is small. It is one layer, in one model. And sharpening still disturbs the model's internal state about ten percent more than the rotation does.

So next, we close that gap, and repeat the test at other layers.

The short version: squeeze attention into fewer directions, at just one layer, and the model reasons worse. The shape matters, not just the size of the change.
