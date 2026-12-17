#include "llguidance.h"

int consumer_uses_llguidance_header(void) {
  LlgConstraintInit init = {0};
  llg_constraint_init_set_defaults(&init, NULL);
  return init.tokenizer == NULL;
}
