# Pilot study: full explainer — voice-over script

Length 13:04. Llama 3 8B Instruct, edit at layer 14, benchmark v4. Numbers use the corrected scorer (Dec 13).

## 0:00  Opening

Give a language model forty-eight simple facts. Then ask it: who is the coach of the doctor of Orla Bexley? It has to make two hops. Orla's doctor is Silas. And Silas's coach is Rhea. Now we make one small change inside the model, at a single layer. And it answers: Arjun. Arjun is in the facts. But he is Silas's accountant, not his coach. So what did we change, and why did the reasoning break? This video walks through the whole pilot study: the idea, the method, the results, and what they mean for the proposal.

## 0:35  The idea

Inside a transformer, every token is a long list of numbers. Think of it as a point in space. Put many tokens together, and you get a cloud. And that cloud has a shape. Sometimes it spreads out in many directions. Sometimes it is squeezed into just a few. That is called spectral collapse. People suspect that collapse hurts reasoning. But seeing two things together doesn't prove that one causes the other. So we don't just watch. We change the shape ourselves, and check whether the reasoning breaks. Our hypothesis: squeezing the cloud makes multi-step reasoning worse, and by more than a random change of the same size.

## 1:13  The proposal

The original proposal tested this the simplest way. Show the model a chain of facts, ask it to answer immediately, and compare one to four hops. The plan used Llama 3.1, with synthetic mentor chains. The pilot first had to make that test honest. The first benchmark gave the answer away in its labels, and the prompts grew longer with every hop. Once we removed both shortcuts, the early positive results disappeared. Then a bigger problem. An eight billion parameter model cannot do two hops in its head. Answering immediately, it is at chance from two hops on, however we tuned the questions. So the pilot changed three things. The model now reasons step by step. A new benchmark has nine kinds of relation and built-in traps. And we use Llama 3, which still makes mistakes partway through a chain, so there is room to see harm.

## 2:07  The test

First, we need a test. Every question comes with forty-eight facts about made-up people, so the model can't rely on memory. Each link you have to follow is one hop. One hop is a simple lookup. Five hops is a long chain, and one slip ruins everything after it. Before changing anything, we tested the normal model, Llama three, with eight billion parameters. If it has to answer immediately, it gets about ninety-two percent at one hop. At two hops, it is no better than guessing. So we let it write out its steps. Now it gets sixty-five percent at two hops, falling to twenty-three percent at seven. The reason is simple. Each step is right about seventy-nine percent of the time, and those errors multiply. We run our experiment on two to five hops, where the score has room to move up or down.

## 2:57  Where we cut in

Llama is a stack of thirty-two layers. We change just one of them: layer fourteen, close to the middle. Each layer does two things. First attention, then a small feed-forward network. Each one adds its result back to the main stream. Attention is how a token looks back and collects information. Here, the model is about to name Silas's coach. So this last token looks for matching words earlier in the text, and pulls in what it finds. Thirty-two attention heads do this in parallel. Their results are joined, and mixed together by one final matrix. What comes out is the attention output. One row for each token, and four thousand and ninety-six numbers in each row. This is our cloud. And this is exactly where we cut in: after attention has finished, and before its result joins the main stream.

## 3:47  The change

Every cloud has a few main directions. The first carries the most energy, then the second, and so on. This falling curve is the spectrum. Our main edit sharpens it. Strong directions get stronger, weak ones fade, and the total energy stays the same. The cloud gets squeezed. We also try the opposite, flattening, which spreads the energy out. But any change could hurt a model, just by disturbing it. So we need a fair control: a random rotation. The shape stays exactly the same. Only the directions change. And we tune the rotation, so that it moves the tokens by the same amount as the sharpening does. So if sharpening hurts more than rotating, it is the shape that matters, not just the size of the change.

## 4:33  Calibration

To build these edits, we first record the attention output at layer fourteen on fifty-six separate calibration questions, including the model's own written reasoning. That gives about fifty-one thousand token rows. From them we find the main directions. One thousand three hundred and eighty directions hold ninety-nine percent of the energy, and both edits act only inside them. Sharpening scales each direction by its own strength, raised to gamma minus one, then rescales so the total energy stays the same. Gamma two sharpens, gamma one changes nothing, and gamma one half flattens. The rotation is a random turn inside the same directions. We search for the turning angle by bisection, until it moves each reasoning token exactly as far as sharpening does. Two details mattered. The very first token soaks up attention and dominated the size measure, so it is never edited. And matching on the prompt alone had left the two edits forty percent apart on the reasoning tokens. Matching on the reasoning tokens fixed that. On new questions, both edits moved the reasoning tokens by zero point three one. The same size.

## 5:45  The experiment

We took four hundred questions, one hundred for each number of hops. Every question is answered seven times: by the normal model, with two strengths of shape change, and with two random rotations matched to each one. That makes two thousand eight hundred answers. Then we score each answer by how many hops it gets right before its first mistake.

## 6:06  The result

The normal model gets sixty-four percent of the hops right. Rotating costs about two points, which is borderline. Sharpening costs more than five. That is a gap of three point three points, between two changes of the same size. The whole ninety-five percent interval is below zero, so it is unlikely to be luck. It also holds on the two hundred questions that our first version of this experiment never used. Flattening, on the other hand, made no clear difference compared with its own rotation. It is the squeezing that hurts.

## 6:39  Is it real?

A three point gap could still be luck, or a quirk of the setup. So before the full study, we ran six checks, on four hundred questions that no earlier run had used for this comparison. First, repeatability. Run the normal model twice, and it gives word for word the same answers, on every question, even on another day and another machine. So any difference comes from the edit. Second, was our rotation just unlucky? We drew eight different rotations of the same size. They score between sixty and sixty-five percent. Sharpening scores fifty-eight, below all eight of them. On average, it costs four point four points more. That is a little more than the first run's three point three, as expected from new questions and eight rotations instead of two. Both point the same way. Third, dose. If the shape matters, stronger sharpening should hurt more. At gamma one and a half, the extra damage is about one point. At two, three and a half. At three, seven. Each doubling of gamma costs about six more points. Fourth, which half of the edit hurts: boosting the strong directions, or fading the weak ones? Each alone seems to do some damage, and we can't yet tell them apart. Fifth, single lookups. On one-hop questions, sharpening does no extra damage. Even in long chains, the first step is fine. The extra failures start at step two, once the model has to chain. Sixth, is that only because later steps sit further into the answer? A single lookup placed just as late is not affected. So it is the chaining, not the position.

## 8:14  Looking inside

To see why, we recorded the attention output at six layers, and asked three questions. One. How many directions are in use? That is what stable rank, effective rank, participation ratio, top energy and decay slope all measure. Sharpening cuts the stable rank from six to two and a half. But two layers later, it is almost back to normal. So the rank recovers quickly. Two. Which directions are in use? Subspace overlap compares them with the normal model. Here, the damage lasts. After sharpening, later layers stay further from their normal directions than they do after rotating. Three. Does attention push towards the right person? At layer twenty-two, that push is about five times stronger in correct steps than in wrong ones. Yet their stable rank is practically the same.

## 9:03  What goes wrong

To see what breaks, we label each answer's first mistake. Did the model follow the wrong relation, like mentor instead of doctor? Or the right relation, but land on the wrong person? Wrong lookups don't increase. What grows is wrong relations at step two or later. Seven and a half percent of questions for the normal model, nine for rotations, nineteen with sharpening, and twenty-six and a half at gamma three. More than half of these errors simply repeat the relation from the step before. The model loses its place in the plan. And the facts themselves survive. Feed the normal model's correct text through the sharpened model, and it still prefers the right person at each step, as strongly as before. One honest note. Our first scorer missed relations written as verbs, like, is represented by. Fixing it changed only these error labels. Hops right and final answers did not change at all. But the extra wrong relations with sharpening grew from four and a half to ten points.

## 10:04  Where and when

Two last questions. Where in the answer does the harm happen? And once it happens, can the model recover? Edit only while the model reads the question, and there is no harm at all. Edit only while it writes its answer, and you get all of the harm. Sparing just the plan line at the start of the answer changes nothing. Then we sharpened at layer fourteen, and subtracted exactly that change again, a few layers later. Undo it at layer fifteen or sixteen, and the extra wrong-relation errors almost vanish. Undo it at eighteen, and more than half remain. At twenty-two, most remain. Layers sixteen to twenty-two turn a small change into a lasting mistake. The overall score is noisier. Undoing recovers about half of the lost hops at most layers, and the intervals overlap, so we can't name one point of no return.

## 10:55  Our explanation

Put together: what matters is not how many directions attention uses, but which ones. Our working explanation. Sharpening turns up the loudest, shared directions, and turns down quieter ones. The quiet ones seem to carry the bookkeeping of a chain: which relation comes next. Later layers then amplify the change. The spectrum looks normal again by layer sixteen, but by layer twenty-two the lost bookkeeping is locked in. This makes testable predictions. A probe for which relation comes next should get worse under sharpening. And patching the clean signal back in, between layers sixteen and twenty-two, should repair the answers.

## 11:35  For the proposal

So what does this mean for the proposal? The core hypothesis holds. Concentrating the attention output's spectrum harms multi-step reasoning, beyond the size of the change, and the harm grows with the dose. But it is more specific than first stated. The harm is not to single lookups, and not to reading the facts. It is to keeping track of a chain while reasoning step by step, and later layers amplify it. The design changes to match. The main outcome becomes hops right before the first mistake, with wrong relations as the mechanism measure. The test uses the new benchmark, Llama 3, and edits calibrated on the reasoning tokens. The limits are clear. One model and one layer so far. Effects of about four points. Flattening looked protective in the first run, but not when we checked again. And every pilot question has now been used.

## 12:28  Next

Next is the full study. Several models, not just one. A range of gammas, from flattening to strong sharpening. Several layers, early, middle and late. And several rotation seeds for every setting. It runs on a freshly generated test set, with the main comparison and the analysis fixed in advance: sharpening against its matched rotations, on hops right. The short version. Squeeze attention into fewer directions, at just one layer, and the model loses track of its reasoning chain. The shape matters, not just the size of the change.
