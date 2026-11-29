class Model_7 {
    constructor(para) {
        this.labels = ["apple","eye","cell phone","hat","face","moon","sun","cup","ice cream","pencil","ear","book","lollipop","leaf","t-shirt","car","palm tree","tree","line","mountain"];

        // JSON numbers the dense layers L3..L5 after the two conv layers; they are stored here as L2..L4.
        this.K1 = math.matrix(para.K1);
        this.c1 = math.matrix(para.b1);

        this.K2 = math.matrix(para.K2);
        this.c2 = math.matrix(para.b2);

        this.L2 = math.matrix(para.L3);
        this.b2 = math.matrix(para.b3);

        this.L3 = math.matrix(para.L4);
        this.b3 = math.matrix(para.b4);

        this.L4 = math.matrix(para.L5);
        this.b4 = math.matrix(para.b5);

        this.L1_n = [];
		this.L2_n = [];
		this.L3_n = [];
		this.ang = 120;
		this.r = 20;

		this.dot_pos = 6;
		this.dot_num = 3;

		let y1 = 200, y2 = 200, y3 = 170;
		for (let i = 0; i < 15; i++) {this.L1_n.push([900,  y1]);y1 += 40;}

		for (let i = 0; i < 15; i++) {this.L2_n.push([1050,  y2]);y2 += 40;}

		for (let i = 0; i < 20; i++) { this.L3_n.push([1200, y3]); y3 += 33;}

        this.featureBoards = [];   // 1st conv after ReLU, 16 maps  (26x26)
		this.featureBoards2 = [];  // 2nd conv after ReLU, 32 maps  (11x11)

		let Y = 160;
		for (let i = 0; i < 16; i++) {
		    this.featureBoards.push(new MatrixBoard({ x: 500, y: Y, rows: 26, cols: 26, cellSize: 1.5 }));
		    Y += 40;
		}

		Y = 160;
		for (let i = 0; i < 16; i++) {
			let X = 670;
			for (let j = 0; j < 2; j++) {
				this.featureBoards2.push(new MatrixBoard({ x: X, y: Y, rows: 11, cols: 11, cellSize: 3.2 }));
				X += 60;
			}
		    Y += 40;
		}
    }

    // Forward pass only (no drawing). X1: 784x1 math.js matrix. Returns the 20 output probabilities.
    forward(X1) {
        const x = math.reshape(math.flatten(X1), [28, 28]).toArray();
        this.empty = x.every(row => row.every(v => v === 0));

        // Conv block 1: (28,28) -> (26,26,16) -> (13,13,16)
        this.conv1 = conv2d(x, this.K1, this.c1);
        this.convrelu1 = math.map(this.conv1, v => Math.max(0, v));
        this.pool1 = maxPool(this.convrelu1);

        // Conv block 2: (13,13,16) -> (11,11,32) -> (5,5,32)
        this.conv2 = conv2d(this.pool1, this.K2, this.c2);
        this.convrelu2 = math.map(this.conv2, v => Math.max(0, v));
        this.A1 = maxPool(this.convrelu2);

        // Dense block
        this.Z2 = math.add(math.multiply(this.L2, flattenHWC(this.A1)), this.b2);
        this.A2 = math.map(this.Z2, v => Math.max(0, v));
        this.A2_data = this.A2.toArray();

        this.Z3 = math.add(math.multiply(this.L3, this.A2), this.b3);
        this.A3 = math.map(this.Z3, v => Math.max(0, v));
        this.A3_data = this.A3.toArray();

        this.Z4 = math.add(math.multiply(this.L4, this.A3), this.b4);
        this.A4 = softmax(math.flatten(this.Z4));
        this.A4_data = this.A4.toArray();
        return this.A4_data;
    }

    // Copy the post-ReLU feature maps of the last forward pass into the boards.
    updateMaps() {
        this.featureBoards.forEach((b, i) => this.empty ? b.clear() : b.setMatrix(featureMap(this.convrelu1, i)));
        this.featureBoards2.forEach((b, i) => this.empty ? b.clear() : b.setMatrix(featureMap(this.convrelu2, i)));
    }

    draw(X1, cell_pos, show_shadow, show_lines, show_labels) {
        if (X1 !== this._lastX) {   // the board returns a new matrix only when the drawing changes
            this.forward(X1);
            this.updateMaps();
            this._lastX = X1;
        }
        const empty = this.empty;

        for (const b of this.featureBoards) b.draw();
        for (const b of this.featureBoards2) b.draw();

		push();
		if(show_labels){
			noFill();
			stroke("#D3DAD9");
			strokeWeight(2);
			rect(850,145,260,700,20,0,20,0);
			rect(450,145,150,700,0,20,0,20);
			rect(650,145,150,700,0,20,0,20);
		}

		if(show_shadow){
				drawingContext.shadowBlur = 10;
				drawingContext.shadowColor = color(10);
				drawingContext.shadowOffsetX = this.r*sin(this.ang);
				drawingContext.shadowOffsetY = this.r*cos(this.ang);
			}
		
		stroke(255);
  		strokeWeight(0.1);

		push();
		fill("#09154050");
		rect(this.L1_n[0][0]-70/2,150,70,640,20,20,20,20);
		pop();

		push();
		fill("#21183250");
		rect(this.L2_n[0][0]-70/2,150,70,640,20,20,20,20);
		pop();

		pop();
		if(!empty && show_lines){
			push();
			for(let i=0;i<this.L2_n.length;i++){
			  for(let j=0;j<this.L1_n.length;j++){
			    let c2 = map(this.A3_data[i][0],0,0.8,0,1);
			    stroke(255, 209, 209,c2*255);
			    strokeWeight(1);
			    line(this.L1_n[j][0],this.L1_n[j][1],this.L2_n[i][0],this.L2_n[i][1]);
			  }
			}
			pop();

			push();
			for(let i=0;i<this.L2_n.length;i++){
			  for(let j=0;j<this.L3_n.length;j++){
			    let c3 = map(this.A4_data[j],0,0.8,0,1);
			    stroke(226, 62, 87,c3*255);
			    strokeWeight(1);
			    line(this.L3_n[j][0],this.L3_n[j][1],this.L2_n[i][0],this.L2_n[i][1]);
			  }
			}
			pop();
		}

		push();

		if(show_shadow){
				drawingContext.shadowBlur = 10;
				drawingContext.shadowColor = color(10);
				drawingContext.shadowOffsetX = this.r*sin(this.ang);
				drawingContext.shadowOffsetY = this.r*cos(this.ang);
			}

		push();
		for(let i=0;i<this.L1_n.length;i++){
			if((i>=this.dot_pos) && i<=(this.dot_pos+this.dot_num-1)){
				stroke(100,100,255);
				strokeWeight(1);
				fill(0);
				circle(this.L1_n[i][0],this.L1_n[i][1],10)
			}else{
				rectMode(CENTER,CENTER);
				let c1 = map(this.A2_data[i],0,12,0,1);
				stroke(100,100,255);
				strokeWeight(1);
				fill(c1*100,c1*100,c1*255);
				rect(this.L1_n[i][0],this.L1_n[i][1],40,30,20,0,20,0);

				push();
				textSize(10);
				textAlign(CENTER, CENTER);
				fill(255);
				text(this.A2_data[i][0].toFixed(3),this.L1_n[i][0],this.L1_n[i][1]);
				pop();
			}
		}
		pop();

		push();
		for(let i=0;i<this.L2_n.length;i++){
		  	if((i>=this.dot_pos) && i<=(this.dot_pos+this.dot_num-1)){
				stroke(255,209,209);
				strokeWeight(1);
				fill(0);
				circle(this.L2_n[i][0],this.L2_n[i][1],10)
			}else{
				rectMode(CENTER,CENTER);
				let colo = map(this.A3_data[i][0],0,18,0,1);
				stroke(255,209,209);
				strokeWeight(1);
				fill(colo*255,colo*209,colo*209);
				rect(this.L2_n[i][0],this.L2_n[i][1],40,30,0,20,0,20);

				push();
				textSize(10);
				textAlign(CENTER, CENTER);
				fill(255);
				text(this.A3_data[i][0].toFixed(3),this.L2_n[i][0],this.L2_n[i][1]);
				pop();
			}
		}
		pop();

		push();
		for(let i=0;i<this.L3_n.length;i++){
		  rectMode(CENTER,CENTER);
		  let colo = map(this.A4_data[i],0,1,0,1);
		  stroke(255,62,87);
		  strokeWeight(1);
		  fill(colo*255,colo*62,colo*87);
		  rect(this.L3_n[i][0],this.L3_n[i][1],60,22,0,20,20,20);

		  push();
		  textSize(15);
		  textAlign(CENTER, CENTER);
		  fill(255);
		  text(this.A4_data[i].toFixed(3),this.L3_n[i][0],this.L3_n[i][1]);
		  pop();
		}
		pop();

		pop();


		push()
		rectMode(CENTER,CENTER);
		if(show_shadow){
			drawingContext.shadowBlur = 10;
			drawingContext.shadowColor = color(10);
			drawingContext.shadowOffsetX = this.r*sin(this.ang);
			drawingContext.shadowOffsetY = this.r*cos(this.ang);
		}
  		fill("#21212190");
  		stroke(255);
  		strokeWeight(0.1);
  		rect(1370,440,230,60,20,0,20,20);
  		if(!empty){
		    fill("#D3DAD9");
		    textSize(50);
		    //stroke(252, 173, 56);
  			//strokeWeight(5);
  			noStroke();
		    textAlign(CENTER, CENTER);
		    text(this.labels[this.predict()],1370,430);
		}
	    pop();

	    if(show_labels){
			push();
		    textSize(15);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text("Fully Connected Layer",(2*850+260)/2,130);
		    pop();

		    push();
		    textSize(15);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text("1st Convolutional Layer",(2*450+150)/2,130);
		    pop();

		    push();
		    textSize(15);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text("16 Filters",(2*450+150)/2,830);
		    pop();

		    push();
		    textSize(15);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text("2nd Convolutional Layer",(2*650+150)/2,130);
		    pop();

		    push();
		    textSize(15);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text("32 Filters",(2*650+150)/2,830);
		    pop();

		    push();
		    textSize(15);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text("60 Neurons",(2*this.L1_n[0][0])/2,820);
		    pop();

		    push();
		    textSize(15);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text("40 Neurons",(2*this.L2_n[0][0])/2,820);
		    pop();

		    push();
		    textSize(20);
		    fill("#D3DAD9");
			textAlign(CENTER, CENTER);
			text("Prediction",(2*1370)/2,500);
		    pop();

		    push();
			let info = "Trained using JAX (Python)\n" +
			             "Parameters: 56,120\n" +
			             "Test Accuracy: 91%\n" +
			             "Epochs: 30\n" +
			             "Loss Function: Cross-Entropy\n" +
			             "Optimizer: Mini-Batch Adam.";

			textSize(15); textAlign(CENTER, CENTER); fill(255); textLeading(25);
			text(info, 260, 690);
			pop();

			push();
			textSize(20); textAlign(CENTER, CENTER); fill("#D3DAD9"); textLeading(18);
			text("Quick Draw!\n20 classes classification\nDraw an Apple", 270, 180);
			textLeading(30);
			pop();
		}

        
    }

    predict() {
        return this.A4_data.indexOf(Math.max(...this.A4_data));
    }
}
