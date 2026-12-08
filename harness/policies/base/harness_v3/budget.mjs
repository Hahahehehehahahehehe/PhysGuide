// Model-issued calls, primitive actions, and host transport polls are distinct.
export class DecisionBudget {
 constructor(limit=128){if(limit!==null&&(!Number.isInteger(limit)||limit<1))throw Error('Invalid decision cap');this.limit=limit;this.used=0;this.actions=0;this.invalid=0;this.transportPolls=0;}
 charge(){if(this.limit!==null&&this.used>=this.limit)return false;this.used++;return true;}
 action(count){this.actions+=count;}
 snapshot(){return {decision_calls_used:this.used,decision_calls_remaining:this.limit===null?null:Math.max(0,this.limit-this.used),
  primitive_actions_submitted:this.actions,invalid_calls:this.invalid,transport_polls:this.transportPolls};}
}
