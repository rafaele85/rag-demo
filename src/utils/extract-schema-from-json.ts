import fs from 'fs/promises';
import * as json2ts from 'json2ts';

const main = async () => {
  const f = await fs.readFile("train-v2.0.json");
//  const json = JSON.parse(f);
  const types = json2ts.convert(f);
  console.log(types);
};

void main();

export {}

