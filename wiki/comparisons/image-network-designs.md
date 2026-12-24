---
title: "Image network designs: from AlexNet to Swin"
type: comparison
tags: [CNN, CV, ViT, transformer, image-classification, depth, efficiency]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [krizhevsky2012imagenet, simonyan2015vgg, szegedy2014googlenet, he2016resnet, howard2017mobilenet, tan2019efficientnet, dosovitskiy2021vit, touvron2021deit, liu2021swin]
compares: [src-alexnet-2012, src-vggnet-2014, src-googlenet-2014, src-resnet-2015, src-mobilenet-2017, src-efficientnet-2019, src-vit-2020, src-deit-2020, src-swin-2021]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Image network designs: from AlexNet to Swin

> **Status: `cross-verified`.** A `comparison` page synthesised from the nine source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## In short

All nine papers train a network that looks at a photograph and names what it shows. They set out to solve different problems, and that explains much of how the networks differ *(this page's reading)*:

- **Make a large network trainable at all:** AlexNet (2012).
- **Go deeper:** VGG (2014) and ResNet (2015).
- **Spend parameters and computation with care:** GoogLeNet (2014), MobileNet (2017) and EfficientNet (2019).
- **Carry the Transformer over to images:** ViT (2020), DeiT (2020), which asks for less data, and Swin (2021), which adds several scales. The Transformer is a design from language processing that works with attention instead of convolution.

The papers report their accuracy under different conditions. This page therefore gives each number with its conditions and does not rank the networks. The years are those of the first appearance, often as a preprint.

## 🎓 For the newcomer

- **Intuition.** Imagine nine teams that build a reader for photographs. One team asks how to train a big reader before the money runs out. Others ask how many reading steps are useful, how to read well on a telephone, or whether the reader must look at small neighbourhoods first. Each team is right to build something else, because each has another question. *(An illustration, this page's own.)*
- **Words used below** *(short explanations; general background unless a paper is named)*.
  - **Layer**: one step of calculation. **Depth** is the number of layers, and **width** is how many numbers (channels) each layer hands on at every place of the image.
  - **Parameters**: the numbers inside the network that training sets.
  - **Convolution**: a small filter that is moved over the image and looks at one neighbourhood at a time. See [convolution](../concepts/convolution.md). A network built from such layers is a *convolutional network*.
  - **Self-attention**: a step in which each piece of the input takes information from other pieces, wherever they are. See [self-attention](../concepts/self-attention.md). It is the core of the **Transformer**.
  - **Multiply-adds** (some papers say FLOPs): a count of the arithmetic needed for one image.
  - **ImageNet**: a large collection of labelled photographs. The papers mostly use a part of it with 1000 classes. On this page, "ImageNet" without an addition means this part. The AlexNet, ViT and Swin papers also name larger versions, with about 21,000 or 22,000 classes and 14 to 15 million images. **ILSVRC** is the yearly competition on such a part.
  - **Top-1 error**: the share of images for which the first guess is wrong. **Top-5 error**: the share for which the right label is not among the five best guesses. Accuracy is 100% minus the error.
- **Analogy: assumptions and sample size** *(adapted from the ViT source page; an illustration, not an identity)*. A regression model with strong assumptions often does well in a small study, because the assumptions stand in for data. A flexible model needs a large study, but can then do better. A convolutional network is like the first: it is built on the assumption that neighbouring pixels belong together. ViT is like the second. The analogy ends here: the assumptions of a network lie in its wiring and not in a statistical distribution.
- **Why it matters.** Who reads that "network A is more accurate than network B" should ask what each was built for, what it was trained on and how it was tested. The sections below follow these questions.

## What each paper set out to solve

| Paper | The problem it starts from | Its answer |
|---|---|---|
| [AlexNet, 2012](../sources/src-alexnet-2012.md) | Learning thousands of kinds of objects from millions of images needs a model with a large capacity. Convolutional networks suit images, but they had been "prohibitively expensive to apply in large scale to high-resolution images" | A large convolutional network, split over two graphics processors, with means to train it faster and to limit overfitting |
| [VGG, 2014](../sources/src-vggnet-2014.md) | What does depth contribute? The paper calls it "another important aspect of ConvNet architecture design" | Keep the rest of the design largely fixed, use very small filters, and add layers step by step |
| [GoogLeNet, 2014](../sources/src-googlenet-2014.md) | A bigger network has more parameters, which makes overfitting more likely, especially when labelled images are limited. It also needs much more computation | The *Inception module*, designed so that depth and width can grow "while keeping the computational budget constant" |
| [ResNet, 2015](../sources/src-resnet-2015.md) | From a certain depth on, adding layers to a plain network made even the *training* error higher | A shortcut that adds the input of a block to its output |
| [MobileNet, 2017](../sources/src-mobilenet-2017.md) | Robots, self-driving cars and augmented reality need recognition that is "carried out in a timely fashion on a computationally limited platform" | A cheaper kind of convolution, and two settings that shrink the network |
| [EfficientNet, 2019](../sources/src-efficientnet-2019.md) | "is there a principled method to scale up ConvNets that can achieve better accuracy and efficiency?" | Enlarge depth, width and image size together, in fixed proportions |
| [ViT, 2020](../sources/src-vit-2020.md) | In image recognition, convolutional networks were still dominant, while Transformers had become the usual choice for text | Cut the image into patches and treat them like words in a standard Transformer |
| [DeiT, 2020](../sources/src-deit-2020.md) | The published ViT results used very large external collections of images. How far can such a model get with ImageNet alone? | Another way of training, and an extra token that learns from a teacher network |
| [Swin, 2021](../sources/src-swin-2021.md) | Things in images vary in size. Tasks that need an answer for many places in an image can need many more pieces than naming the whole image does. ViT works with one patch size and lets every patch attend to all others | Attention inside small windows, and patches that are merged from stage to stage |

## The building blocks

### Networks of convolutions

**AlexNet** has five convolutional layers and then three *fully connected* ones, in which every number depends on all numbers of the layer before *(general background)*. The filters shrink from 11×11 pixels in the first layer to 5×5 in the second and 3×3 in the others. One graphics processor with 3 GB had too little memory, so the network runs on two that exchange information only in certain layers. Its nonlinear step, the ReLU, sets negative numbers to zero. The authors report that deep convolutional networks train several times faster with it than with tanh, another such step.

**VGG** uses one small filter, 3×3, throughout; one of its six configurations adds some 1×1 filters. Two 3×3 layers in a row look at a field of 5×5, and three look at 7×7. With the same number of channels, one 7×7 layer would need 81% more parameters than the stack of three. The stack also has three nonlinear steps instead of one.

**GoogLeNet** does not choose one filter size. Its Inception module runs filters of 1×1, 3×3 and 5×5 and a pooling step (which summarises small neighbourhoods) side by side and joins the results. Large filters are expensive, so 1×1 convolutions first reduce the number of channels.

**ResNet** starts from a plain network that is "mainly inspired by the philosophy of VGG nets" and adds shortcuts. Each block then learns a change to its input. In the versions with 50 and more layers, a block has three convolutions: a 1×1 that reduces the channels, a 3×3, and a 1×1 that restores them. See [residual-connection](../concepts/residual-connection.md).

**MobileNet** splits the convolution into two steps, in every convolutional layer but the first. An ordinary convolution looks at the neighbourhood and mixes the channels in one go. Here one filter per channel looks at the neighbourhood, and then a 1×1 convolution mixes the channels. With 3×3 filters this needs 8 to 9 times less computation, "at only a small reduction in accuracy". The paper did not invent this *depthwise separable* convolution and names its origin. Two settings make the network thinner or its input image smaller.

**EfficientNet** is mostly about enlarging a network. Its small starting network, B0, was found by an automatic search that weighed accuracy against computation. The blocks come from earlier work. One then fixes how much depth, width and image size should grow relative to each other, and enlarges all three by one common setting. This gives the larger versions B1 to B7.

### Networks of attention

**ViT** cuts the image into patches, for example of 16×16 pixels. Each patch becomes a list of numbers, a *token*, and the row of tokens goes through a Transformer. The authors followed the original design "as closely as possible". Every patch can take information from every other patch in the first layer already. The network is told little about the layout of images and has to learn from data which patches are neighbours.

**DeiT** keeps ViT's design almost unchanged, apart from one optional addition. Beside the patches and the token that collects the answer, there can be a second token, the *distillation token*. It learns from the decisions of a teacher, by default a convolutional network. Apart from this token, what DeiT changes is above all the way of training.

**Swin** starts with small patches of 4×4 pixels and merges neighbouring patches between its four stages, so that the grid becomes coarser. Attention stays inside windows of 7×7 patches. In every second block the windows are shifted, so that information can cross their borders. With a fixed window size and width, the cost of attention grows in proportion to the number of patches. In ViT's kind of attention, one part of the cost grows with its square.

## Depth, size and training data

| Network | Layers, as the paper counts them | Parameters | Images used for training |
|---|---|---|---|
| AlexNet | 8 | 60 million | About 1.2 million |
| VGG | 11 to 19 | 133 to 144 million | 1.3 million |
| GoogLeNet | 22, or 27 with pooling | "12× fewer" than AlexNet; about 6.8 million according to the MobileNet and EfficientNet papers | About 1.2 million |
| ResNet | 18 to 152 | Not on the source page for ImageNet; the EfficientNet paper lists 26 million for 50 layers and 60 million for 152 | 1.28 million |
| MobileNet | 28, with the two steps of a separable convolution counted apart | 4.2 million for the full version | ImageNet, no count on the source page |
| EfficientNet | 18 for B0 *(this page's sum of the paper's table)* | 5.3 million (B0) to 66 million (B7) | ImageNet, with 25,000 training images set aside |
| ViT | 12, 24 or 32 | 86, 307 or 632 million | 1.3 million (ImageNet), 14 million (a larger ImageNet version) or 303 million (an in-house collection) for a first training, then a second one on the target data |
| DeiT | 12 | 86 million (Base) | 1.28 million |
| Swin | 12 or 24 *(this page's sums over the four stages)* | 29 (T), 88 (B) and 197 million (L) | 1.28 million, or first the 14.2 million of a larger ImageNet version |

Three cautions *(this page's reading)*:

- **A layer is not a fixed unit.** One layer of ViT holds an attention step and a small network. One layer of VGG is a single convolution or a fully connected layer. In EfficientNet's table a layer is mostly a whole block, while MobileNet counts even the two steps of one convolution.
- **Parameters and depth are different things.** AlexNet with 8 layers and ResNet with 152 have about 60 million parameters each.
- **1.2, 1.28 or 1.3 million images?** For VGG, GoogLeNet and ResNet these are different roundings of one training set, that of ILSVRC-2012. AlexNet's figure belongs to another edition: most of its experiments used ILSVRC-2010.

## From built-in assumptions to more data

The convolutional networks have knowledge about images built in. The AlexNet paper says that such networks make "strong and mostly correct assumptions about the nature of images (namely, stationarity of statistics and locality of pixel dependencies)". In plain words: the same patterns can turn up anywhere, and neighbouring pixels belong together *(this page's wording)*.

ViT gives most of this up, and the price is data. After a first training on ImageNet alone, ViT-Large did worse than the smaller ViT-Base, and the convolutional networks of the comparison were ahead of ViT. As the training set grew, ViT overtook them. The authors sum up:

> "We find that large scale training trumps inductive bias."

An *inductive bias* is an assumption that is built into the design.

DeiT suggests that a better way of training can make up for part of the missing data *(this page's reading)*. In its table, the ViT of the Base size, trained on ImageNet alone, has 77.9% top-1 accuracy, a value taken over from the earlier paper. DeiT-B without a teacher reaches 83.1%, with the same image size of 384 pixels. The design is nearly the same, so the gap points to the training *(this page's reading)*. The recipe relies heavily on varied copies of the training images ([data-augmentation](../concepts/data-augmentation.md)).

Swin goes back part of the way *(this page's reading)*. Its windows bring back the look at a neighbourhood, and its stages bring back the coarser and coarser grids of a convolutional network. It can therefore serve as the image-reading part of systems that find or outline objects. In four such systems it was compared with a ResNet of 50 layers. On the validation images of the COCO collection, the smallest Swin gained 3.4 to 4.2 points of box average precision (a score for found objects), with slightly larger size, computation and running time.

## What changed the result inside one paper

A comparison inside one paper says more about a design than two headline numbers from different papers *(this page's reading)*. All values refer to ImageNet with 1000 classes. Rows must not be compared with each other.

| Paper | What was compared | Result |
|---|---|---|
| AlexNet | The network with and without any one of its middle layers | About 2% lost in top-1 performance without it |
| VGG | 11, 13, 16 and 19 layers, one image scale of 256 pixels | Top-1 error 29.6, 28.7, 27.0 and 27.3%. With varied image sizes in training and a test scale of 384 pixels, 25.6% for 16 and 25.5% for 19 layers; with a fixed 384 pixels in training and test, 26.8 and 26.9% |
| GoogLeNet | Average pooling instead of fully connected layers at the end | Top-1 accuracy better by about 0.6% |
| ResNet | 34 layers without and with shortcuts | Top-1 error 28.54 and 25.03% |
| MobileNet | Ordinary and separable convolutions | Accuracy 71.7 and 70.6%, parameters 29.3 and 4.2 million, multiply-adds 4,866 and 569 million |
| EfficientNet | The same small network made deeper, wider, or fed with larger images, against all three together, at nearly equal computation | Top-1 accuracy 79.0, 78.9 and 79.1%, against 81.1% |
| ViT | First training on 1.3, 14 or 303 million images | The larger versions show their full benefit only with the largest set |
| DeiT | Base size without a teacher, with a teacher's decisions but no extra token, and with the distillation token | Top-1 accuracy 81.8, 83.0 and 83.4% at 224 pixels |
| Swin | Smallest version without and with shifted windows | Top-1 accuracy 80.2 and 81.3% |

The VGG row uses the 16-layer version that has only 3×3 filters. The VGG, ResNet and DeiT values come from the validation set. ResNet used ten cut-outs of each image, Swin one. In the other rows the source pages do not name the data split beside the value.

## Headline results, each with its conditions

| Network | Test data and procedure | One network or several | Result |
|---|---|---|---|
| AlexNet | ILSVRC-2010 test set, average over 10 cut-outs of each image | One | Top-5 error 17.0% |
| AlexNet | ILSVRC-2012 test set | Seven, two of them first trained on a larger ImageNet release of 15 million images | Top-5 error 15.3% |
| VGG | ILSVRC-2014 test set, many cut-outs combined with a pass over the whole image | One | Top-5 error 7.0% |
| VGG | ILSVRC-2014 test set, as submitted | Seven | Top-5 error 7.3% |
| GoogLeNet | Validation set, 144 cut-outs | One | Top-5 error 7.89% |
| GoogLeNet | ILSVRC-2014 test set, 144 cut-outs | Seven | Top-5 error 6.67% |
| ResNet, 152 layers | Validation set, 10 cut-outs | One | Top-5 error 5.71%, top-1 error 21.43% |
| ResNet, 152 layers | Validation set. For its best results the paper averages over several image scales | One | Top-5 error 4.49%, top-1 error 19.38% |
| ResNet | ImageNet test set | Six of different depth | Top-5 error 3.57% |
| MobileNet, full version | ImageNet, images of 224 pixels. The source page names neither the split nor the number of cut-outs | One | "ImageNet Accuracy" 70.6% |
| EfficientNet-B7 | Validation set, one cut-out | One | Top-1 accuracy 84.3% |
| ViT, Huge | ImageNet, after a first training on an in-house collection of 303 million images, second training at 518 pixels. The source page names neither the split nor the number of cut-outs | One, mean ± standard deviation of three runs of the second training | Top-1 accuracy 88.55 ± 0.04% |
| DeiT-B | Validation set, ImageNet only, then a second training at 384 pixels. The paper counts the first training as 300 epochs, but one such epoch covers a third of the images, in several varied copies. The source page names one cut-out for the 83.1% | One, without and with a teacher | Top-1 accuracy 83.1 and 84.5% |
| Swin-B | Validation set, one cut-out, ImageNet only, 224 pixels | One | Top-1 accuracy 83.5% in the paper's main table, 83.3% in its text |
| Swin-L | Validation set, one cut-out, 384 pixels, after a first training on the 14.2 million images of a larger ImageNet version | One | Top-1 accuracy 87.3% |

**Why this is not a league table** *(this page's reading)*. The rows differ in the measure, in the test images, in the number of cut-outs, in the number of networks and in the data used for training. Two examples show how much hangs on this:

- **The same network, three values.** ResNet with 152 layers has a top-1 error of 21.43% in its own paper with ten cut-outs, and of 19.38% as its best single-network result. The EfficientNet paper lists it with an accuracy of 77.8% from one cut-out, which is an error of 22.2% *(this page's subtraction)*.
- **The same name, two accuracies.** The GoogLeNet paper gives no top-1 accuracy. The MobileNet paper lists GoogLeNet with 69.8% "ImageNet Accuracy", the EfficientNet paper with 74.8% top-1.

The VGG authors write that their single network outperforms a single GoogLeNet by 0.9%. Their 7.0% comes from the test set. The GoogLeNet value, 7.89%, comes from the validation set.

## What the papers say about each other

This page is not a family tree. It gives only what some papers say themselves:

- **VGG** says that its designs follow principles "inspired by Ciresan et al. (2011); Krizhevsky et al. (2012)". The second is the AlexNet paper. It also says that GoogLeNet "was developed independently of our work".
- **ResNet** names VGG as the inspiration of its plain starting network, as quoted above.
- **EfficientNet** tries its way of enlarging on MobileNets and on ResNet too. For its own starting network it names another work: "Inspired by (Tan et al., 2019), we develop our baseline network".
- **DeiT** states: "We build upon the visual transformer architecture from Dosovitskiy et al. (2020)". That is the ViT paper.
- **Swin** describes its block as a Transformer block in which the attention step is replaced "by a module based on shifted windows".

## Common confusions

- **"Deeper is always better."** In VGG the error levelled off at 19 layers. In ResNet's experiments, a plain network with 34 layers was worse than one with 18. With shortcuts, 34 layers were better than 18, but on a set of small images a residual network of 1202 layers did worse than one of 110. The authors put this down to overfitting and not to a difficulty of training.
- **"Few parameters means little computation."** The two are counted apart. When MobileNet gets a smaller input image, the computation falls and the parameters stay the same.
- **"Little computation means fast."** MobileNet reports multiply-adds and not measured running times. The EfficientNet paper measured running time separately, for two pairs of networks on one type of processor.
- **"ViT beats convolutional networks."** In its paper this depended on a first training with very many images.
- **"Data-efficient means few labels."** DeiT needs no large external collection, but it is trained on the labelled training images of the 1000-class part, 1.28 million.
- **"VGG won in 2014."** GoogLeNet won the classification task and VGG came second. VGG won the localisation task, which also asks where the object is.
- **Names.** "AlexNet" does not occur in the AlexNet paper. "VGG16" and "VGG19" are names that others gave to two of the VGG configurations. "GoogLeNet" is one network of the Inception design.

## What the cited pages do not answer

- **Which network is best under equal conditions?** No cited page reports a test in which all nine were trained and tested in the same way.
- **How much comes from the design and how much from the training?** Training recipes changed over these years as well. The EfficientNet source page notes that, for its lead over older networks, the paper names better architectures, better scaling and better training settings together, without separating them.
- **Why does the Inception module work?** The authors warn that "it is still questionable whether its quality can be attributed to the guiding principles that have lead to its construction".
- **How do EfficientNet's blocks work?** Its source page names them and their origin and does not explain them.
- **What does this mean for medical images?** The cited pages report no separate result on medical images. A result on photographs does not answer the question.

## Connections

- [src-alexnet-2012](../sources/src-alexnet-2012.md) (grounded-in) AlexNet: The paper is the source for the starting point: a very large convolutional network, several means to keep it from learning its training images by heart, and the finding that removing any convolutional layer made it worse.
- [src-deit-2020](../sources/src-deit-2020.md) (grounded-in) DeiT: DeiT trains a ViT-style model without outside images. It uses a different training strategy and adds a token through which the model learns from a teacher.
- [src-efficientnet-2019](../sources/src-efficientnet-2019.md) (grounded-in) EfficientNet: The paper is the source for enlarging a network evenly: depth, width and image size grow together in fixed proportions, whereas earlier work commonly enlarged only one of the three.
- [src-googlenet-2014](../sources/src-googlenet-2014.md) (grounded-in) GoogLeNet: The paper is the source for spending computation with care: a bigger network has more parameters and needs far more computation, so its design condenses the data before the costly large filters are applied.
- [src-mobilenet-2017](../sources/src-mobilenet-2017.md) (grounded-in) MobileNets: The paper is the source for a cheaper kind of convolution: one step filters every channel of the image data by itself, and a second step combines the channels. This drastically reduces computation and the size of the network.
- [src-resnet-2015](../sources/src-resnet-2015.md) (grounded-in) ResNet: The paper is the source for the trouble with very deep networks: when layers were simply stacked, more of them raised even the training error. With shortcuts that add a block's input to its output, very deep networks were easy to train.
- [src-swin-2021](../sources/src-swin-2021.md) (grounded-in) Swin Transformer: The paper is the source for attention inside small windows that shift from one step to the next, and for patches that are merged in deeper layers. Computation then grows only in proportion to the size of the image.
- [src-vggnet-2014](../sources/src-vggnet-2014.md) (grounded-in) VGGNet: The paper is the source for what depth contributes: it keeps the other settings fixed, uses very small filters in all layers and adds layer after layer, which made the networks clearly more accurate.
- [src-vit-2020](../sources/src-vit-2020.md) (grounded-in) ViT: The paper is the source for treating an image like a text: it is cut into patches, and a standard Transformer handles them like words. Such a network generalises poorly when it is trained on too little data.
- [convolution](../concepts/convolution.md) (treats) Convolution: Convolution moves a small learned filter over the image. The older networks, from AlexNet to EfficientNet, are built from this step, and much of what separates them is how they arrange it and save on its cost.
- [residual-connection](../concepts/residual-connection.md) (treats) Residual connection: A residual connection adds the input of a block of layers to the block's result. This shortcut is the answer ResNet gave when plain networks became harder to train with more layers.
- [self-attention](../concepts/self-attention.md) (treats) Self-attention: Self-attention lets each piece of an image take information from other pieces. It is the central step of the later networks ViT, DeiT and Swin and sets them apart from networks built on small moving filters.
- [src-knowledge-distillation-2015](../sources/src-knowledge-distillation-2015.md) (related) Knowledge distillation (the 2015 paper): The paper describes distillation: what a large, cumbersome model has learned is passed on to a small one by a special kind of training. DeiT adapts this idea: an extra token learns from the decisions of a teacher network.
- [src-transformer-2017](../sources/src-transformer-2017.md) (related) Transformer: The paper introduces the attention-based Transformer and reports translation experiments. ViT, DeiT, and Swin adapt Transformer designs for images.
- [data-augmentation](../concepts/data-augmentation.md) (related) Data augmentation: Data augmentation makes varied copies of the training images, such as cut-outs and mirror images. DeiT relies on it heavily to train a network of the ViT kind without a huge outside collection of images.
- [transfer-learning](../concepts/transfer-learning.md) (related) Transfer learning: Transfer learning reuses what a model learned in earlier training. ViT and Swin illustrate this by training on large image collections before adapting to downstream tasks.
- [transformer-lineage](../lineages/transformer-lineage.md) (related) Transformer lineage: ViT is one of the image designs that are compared side by side. The family tree shows where it comes from: it brought the design of the Transformer from language to images.
